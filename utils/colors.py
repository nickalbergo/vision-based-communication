# Nick Albergo
# GUI/text color mapping
from dataclasses import dataclass

@dataclass(frozen=True)
class COLOR:
    RED = '\033[91m'
    ORANGE = '\033[38;5;214m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    MAGENTA = '\033[95m'
    CYAN = '\033[96m'
    RESET = '\033[0m'
    
# String -> COLOR
COLOR_MAP = {name.lower(): value for name, value in COLOR.__dict__.items()
             if not name.startswith("__") and isinstance(value, str)}

# Convert an BGR triplet to a truecolor escape code, if wanting to match GUI color to text
def bgr_to_ansi(bgr: tuple, background = False) -> str:
    r, g, b = bgr[2], bgr[1], bgr[0]
    prefix = 48 if background else 38 
    return f"\033[{prefix};2;{r};{g};{b}m"

# Changes terminal to the ANSI color code for a given color name (case-insensitive), or RESET if no match is found
def change_color(name: str):
    c = COLOR_MAP.get(name.lower(), COLOR.RESET)
    print(c, end="")

# Convenience function to clear terminal color
def clear_color():
    print(COLOR.RESET, end="")