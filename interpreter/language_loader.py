# Nick Albergo
# Packages language for ATN, including linking children and calculating LVU based on ordering in YAML per group
# Intrinsic symbols are grouped together for the purposes of LVU computation
import yaml

# Get children (parent can be group or name, children can also be group or name)
def get_children(all_symbols, group, symbol, rel):
    children = []
    # Parent by group
    if group in rel:
        for child in rel[group]:
            if child in all_symbols:
                # Expand children in groups
                for s in all_symbols[child]:
                    children.append(s)
            else:
                children.append(child)
    # Parent by symbol
    elif symbol in rel:
        for child in rel[symbol]:
            if child in all_symbols:
                # Expand children in groups
                for s in all_symbols[child]:
                    children.append(s)
            else:
                children.append(child)
    return children

# Load symbol dictionary and find children
def load_language(path):
    with open(path, 'r') as f:
        raw = yaml.safe_load(f)

    groups = raw.get("group", {})
    relationships = raw.get("relationships", {})
    rel = {}

    for parent, children in relationships.items():
        rel[parent] = children

    i_entities = 0 
    i_values = 0

    nodes = {}

    # Compute LVU based on position in yaml file, relative to other nodes with the same parent
    for group, symbols in groups.items():
        lvu = 1
        if group == "IntrinsicEntity":
            i_entities = len(symbols)
        elif group == "IntrinsicValue":
            i_values = len(symbols)
        if group == "Entity":
            lvu += i_entities
        elif group == "ValueType":
            lvu += i_values

        for s in symbols:
            nodes[s] = {
                "name": s,
                "group": group,
                "lvu": None if (group == "Parameter" or group == "LiteralValue") else lvu,
                "children": get_children(groups, group, s, rel)
            }
            
            lvu += 1
    return nodes