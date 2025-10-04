# Nick Albergo
# Augmented Transition Network data structure used to parse encoded symbols
from pathlib import Path
from enum import Enum
from warnings import warn
from interpreter.language_loader import load_language

# Stop signal for values
LITERAL_STOP = 3
# 0-25 -> a-z
CHAR_MAP = {i: chr(i + ord('a')) for i in range(26)}

# Check for valid binary and return meaning (LVU is mapped to lvu - 1 for binary, LVU = 3 is stop), return stop by default if out of range
def lvu_to_value(lvu):
    # LVU < 1 should never be passed to interpreter, check anyways
    if 0 < lvu < 3:
        return lvu - 1
    return LITERAL_STOP

# Get int -> char mapping for String ValueTypes
def get_char(encoding: int):
    return CHAR_MAP.get(encoding, '')

# Convert binary string to int, signed indicates a starting 1 is negative
def bin_to_int(s: str, signed=True) -> int:
    # Handle empty string, default to 0
    if not s:
        return 0

    val = int(s, 2)

    # Negative start with 1, but the rest is interpreted the same
    if signed:
        if s[0] == '1':
            # Handle cases where we only receive a 1
            if len(s) == 1:
                val = 0
            else:
                # Convert the rest as usual, then flip
                val = int(s[1:], 2)
                val = -val
    return val

# Covnert binary string to char, do not use negative encodings
def bin_to_char(s: str) -> str:
    # Handle empty string, default to blank character
    if not s:
        return ''

    return get_char(bin_to_int(s, False))

class State(Enum):
    START = 0           # Default state; given current node, pick next node directly corresponding to LVU for children
    EA_ARG = 1          # Awaiting EA/VA (accept single value, store in register)
    VA_ARG = 2          
    REGISTER_CHECK = 3  # Check EA/VA, proceed accordingly  
    E_BLOCK = 4         # Processing entities
    V_BLOCK = 5         # Processing value types
    LITERAL = 6         # Processing value literals

class ATNNode:
    def __init__(self, name, group, lvu, children):
        self.name = name
        self.group = group
        self.lvu = lvu
        # List of children
        # NOTE: Children are expected to be ordered by LVU, and in order:
        # Intrinsic Entities -> Entities -> IntrinsicValues -> ValueTypes
        # This is because children are directly indexed by LVU (and offset by entities if accessing ValueTypes)
        # to save computation by accessing index rather than iterating through and searching for a matching LVU of the correct group 
        self.children = children

    def is_intrinsic(self):
        if self.group:
            return ("Intrinsic" in self.group)
        return False

    def is_parameter(self):
        if self.group:
            return "Parameter" in self.group
        return False

    # If LVU exceeds value of children, clamp to highest LVU child
    def get_child_clamped(self, idx):
        if idx > len(self.children) - 1:
            return self.children[-1] 
        return self.children[idx] 

# Define the ATN structure
class ATN:
    def __init__(self, mode_name: str = None):
        # Contains all symbols in the language, by name
        self.nodes = {}
        # Current node in graph
        self.current_node = None
        # Current state
        self.state = State.START
        # States where we immediately add a decoded symbol to the message stream
        self.basic_symbol_states = {State.START, State.E_BLOCK, State.V_BLOCK}
        # States where we set a register (EA/VA)
        self.set_register_states = {State.EA_ARG, State.VA_ARG}
        # ATN registers (for augmenting state with memory)
        self.registers = {}
        # Holding SetRegister values for non-intrinsic entities, not ATN registers but memory for VBC
        self.entity_registers = {}
        # Number of elements per group to help offset into arrays
        self.symbols_per_group = {}
        # Decoded mesage (ignoring EA/VA node)
        self.message = []
        # Final literal       
        self.literal = None
        # Binary string representation of literal being built
        self.bin = [""]
        # For detecting double stops
        self.stop = False
        # Whether or not the literal is done building
        self.literal_complete = False

        self._build_language(mode_name)

    # Load language from yaml using language_loader, then build nodes + link children
    def _build_language(self, mode_name=None):
        pdir = Path(__file__).parent
        default_path = "language.yaml"
        if mode_name:
            ypath = pdir / f"{mode_name}_{default_path}"
            if not ypath.exists():
                warn(f"{str(ypath)} not found in interpreter directory {Path(__file__).parent}, defaulting to {default_path}")
                ypath = pdir / default_path
        else:
            ypath = pdir / default_path

        nodes = load_language(ypath)

        # Initialize nodes and registers
        for n in nodes.values():
            self.nodes[n["name"]] = ATNNode(n["name"], n["group"], n["lvu"], n["children"])

            # 2 parameter registers for EA and VA
            if n["group"] == "Parameter":
                self.registers[n["name"]] = 0

            # VBC registers for storing non-intrinsic entities using SetRegister
            if n["group"] == "Entity":
                self.entity_registers[n["name"]] = []

            # Count symbols per group
            if n["group"] in self.symbols_per_group:
                self.symbols_per_group[n["group"]] += 1
            else:
                self.symbols_per_group[n["group"]] = 1

        ready_node = ATNNode("Ready", None, None, [])

        # Link children
        for node in self.nodes.values():
            node.children = [self.nodes[name] for name in node.children if name in self.nodes]
            # Link top-level dummy node to categories
            if node.group == "Category":
                ready_node.children.append(node)

        # Add ready node
        self.nodes["Ready"] = ready_node
        self.current_node = ready_node

    # Returns register values for named entity
    def get_entity_register(self, entity_name: str):
        return self.entity_registers.get(entity_name, None)

    # For debugging
    def print_nodes(self):
        for n in self.nodes.values():
            print(f"{n.name} ({n.group} group); LVU = {n.lvu}")
            for c in n.children:
                print(f"\t-{c.name}")
            print()

    # Given an LVU, construct a literal from a binary string until finished according to ValueType rules
    def build_literal(self, lvu):
        handlers = {
            "IntegerB": self._build_integer_b,
            "IntegerD": self._build_integer_d,
            "String": self._build_string,
            "IntegerVectorB": self._build_integer_vector_b,
            "IntegerVectorD": self._build_integer_vector_d,
            "Boolean": self._build_boolean,
        }

        name = self.current_node.name
        handler = handlers.get(name)
        if handler:
            handler(lvu)
        else:
            warn(f"Unhandled ValueType {self.current_node.name}, defaulting to value = {lvu-1}")
            self.literal = lvu - 1
            self.literal_complete = True

    # Literal building helper functions
    def _ensure_bin_started(self):
        # Make sure there's at least one slot to append bits into
        if not self.bin:
            self.bin = [""]

    # Generic handler for ValueTypes that are built from a sequence of bits
    # Terminated by LITERAL_STOP with a double-stop meaning "end of whole value".
    def _process_binary_sequence(self, lvu, on_double_stop):
        current_val = lvu_to_value(lvu)
        self._ensure_bin_started()

        if self.stop and current_val == LITERAL_STOP:
            # Double stop -> finalize using provided converter
            self.literal = on_double_stop(self.bin)
            self.literal_complete = True
            self.stop = False
        elif current_val == LITERAL_STOP:
            # Single stop -> start next slot (for next char/int)
            self.bin.append("")
            self.stop = True
        else:
            # Accumulate bit
            self.bin[-1] += str(current_val)
            self.stop = False

    def _build_integer_b(self, lvu):
        # Single integer encoded in binary; LITERAL_STOP finishes it
        current_val = lvu_to_value(lvu)
        self._ensure_bin_started()
        if current_val == LITERAL_STOP:
            # Done; convert first (and only) collected binary string to int
            self.literal = bin_to_int(self.bin[0])
            self.literal_complete = True
        else:
            self.bin[0] += str(current_val)

    def _build_integer_d(self, lvu):
        # Decimal encoded directly as LVU - 1
        self.literal = lvu - 1
        self.literal_complete = True

    def _build_string(self, lvu):
        # String: binary per-character, double stop ends string
        def join_chars(bins):
            # bin_to_char is expected to return "" on empty input
            return "".join(bin_to_char(b) for b in bins)

        self._process_binary_sequence(lvu, join_chars)

    def _build_integer_vector_b(self, lvu):
        # Integer vector encoded as repeated binary ints; double stop ends list
        def bins_to_int_list(bins):
            # Ignore empty strings
            return [bin_to_int(b) for b in bins if b]

        self._process_binary_sequence(lvu, bins_to_int_list)

    def _build_integer_vector_d(self, lvu):
        # Vector of decimals directly from lvu - 1, stop after 3 values
        if self.literal is None:
            self.literal = []
        self.literal.append(lvu - 1)
        if len(self.literal) >= 3:
            self.literal_complete = True

    def _build_boolean(self, lvu):
        # 1 -> False, anything else -> True
        self.literal = False if lvu == 1 else True
        self.literal_complete = True

    # Interpret LVU given current state and node
    # Return true if symbol was added to message (skips EA/VA and intermediate literal building)
    def interpret(self, lvu):
        symbol_decoded = False
        current_node = self.current_node
        idx = lvu - 1

        next_node = self._get_next_state(idx)
        s = self.state

        # Add decoded symbol to message
        if s in self.basic_symbol_states:
            # Can either use a new state for the dummy start node, or just skip here
            if next_node.name != "Ready":
                self.message.append(next_node.name)
                symbol_decoded = True
        # Set EA/VA registers 
        elif s in self.set_register_states:
            self.registers[next_node.name] = idx
        # Process literals
        elif s == State.LITERAL:
            self.build_literal(lvu)
            if self.literal_complete:
                self.message.append(self.literal)
                symbol_decoded = True

        self.current_node = next_node
        return symbol_decoded

    # Compute state transition and return next node to caller
    def _get_next_state(self, idx):
        s = self.state
        node = self.current_node

        # Advance once we see EA next
        if self.state == State.START:
            # For atomic nodes that do not have children, back to start
            if not node.children:
                self._reset_state()
                return self.nodes["Ready"]
            if node.children[0].is_parameter():
                self.state = State.EA_ARG
                return node.get_child_clamped(0)
            return node.get_child_clamped(idx)
        elif self.state == State.EA_ARG:
            self.state = State.VA_ARG
            return node.get_child_clamped(0)
        elif self.state == State.VA_ARG:
            # Check EA/VA registers to determine decoded symbol + next state
            self.state = State.REGISTER_CHECK
        elif self.state == State.E_BLOCK:
            # If IEntity, back to register check state
            if node.is_intrinsic():
                self.state = State.REGISTER_CHECK
            else:
                # No offset here, as the only children of entities are ValueTypes
                self.state = State.V_BLOCK
                return node.get_child_clamped(idx)
        elif self.state == State.V_BLOCK:
            # Only need literals for non-intrinsic values, back to register check state
            if node.is_intrinsic():
                self.state = State.REGISTER_CHECK
            else:
                # Literal values, keep current node
                self.state = State.LITERAL
                return node
        elif self.state == State.LITERAL and self.literal_complete:
            # Literal complete, move current node to literal (as the only child of ValueType is Literal) before checking register for next state
            node = node.children[0]
            self.state = State.REGISTER_CHECK
            # Reset memory for literals
            self._reset_literals()
        # Continue processing literal
        elif self.state == State.LITERAL:
            return node

        # Intermediate state used to advance state/get correct node based on EA/VA registers
        if self.state == State.REGISTER_CHECK:
            # Entity processing, can index directly since entities are first in the children list
            if self.registers["EntityArguments"] > 0:
                self.state = State.E_BLOCK
                self.registers["EntityArguments"] -= 1
                return node.get_child_clamped(idx)
            elif self.registers["AuxValueArguments"] > 0:
                self.state = State.V_BLOCK
                # Values are listed after entities as children, require offsetting by entities
                offset = self.symbols_per_group["Entity"] + self.symbols_per_group["IntrinsicEntity"] 
                self.registers["AuxValueArguments"] -= 1
                return node.get_child_clamped(idx+offset)
            else:
                self._reset_state()
                return self.nodes["Ready"]

    # Reset memory for building literals, called after a literal is complete to prepare for next
    def _reset_literals(self):
        self.literal = None
        self.bin = [""]
        self.stop = False
        self.literal_complete = False

    # Clear EA/VA registers for next message
    def _clear_arg_registers(self):
        self.registers.clear()

    # Reset state information for next message
    def _reset_state(self):
        self.state = State.START
        self.current_node = self.nodes["Ready"]
        self._clear_arg_registers()
        self._reset_literals()
        self.message.append("*END*")
    
    # Called when VBC resets, wipes message buffer in addition to resetting state information
    def reset(self):
        self._reset_state()
        self.message.clear()