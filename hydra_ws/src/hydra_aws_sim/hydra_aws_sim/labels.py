"""Ground-truth semantic label space for the AWS RoboMaker small house.

Single source of truth: used both to inject gz-sim Label plugins into the world
and to generate the Hydra label-space yaml.
"""

# (label id, name, is_object, is_surface_place)
LABELS = [
    (0, "unknown", False, False),
    (1, "floor", False, True),
    (2, "wall", False, False),
    (3, "ceiling", False, False),
    (4, "window", False, False),
    (5, "door", False, False),
    (6, "bed", True, False),
    (7, "sofa", True, False),
    (8, "chair", True, False),
    (9, "table", True, False),
    (10, "cabinet", True, False),
    (11, "wardrobe", True, False),
    (12, "tv", True, False),
    (13, "lamp", True, False),
    (14, "painting", True, False),
    (15, "appliance", True, False),
    (16, "carpet", False, True),
    (17, "nightstand", True, False),
    (18, "trashcan", True, False),
    (19, "decoration", True, False),
    (20, "curtain", False, False),
    (21, "desk", True, False),
    (22, "fitness_equipment", True, False),
]

NAME_TO_ID = {name: idx for idx, name, _, _ in LABELS}

# AWS model-name prefix (as used in small_house.world <model name='...'>) -> label
MODEL_TO_LABEL = {
    "AirconditionerA": "appliance",
    "AirconditionerB": "appliance",
    "BalconyTable": "table",
    "Ball": "decoration",
    "Bed": "bed",
    "Board": "painting",
    "Carpet": "carpet",
    "ChairA": "chair",
    "ChairD": "chair",
    "Chandelier": "lamp",
    "CoffeeTable": "table",
    "CookingBench": "cabinet",
    "Curtain": "curtain",
    "DeskPortrait": "painting",
    "Door": "door",
    "Dumbbell": "fitness_equipment",
    "FitnessEquipment": "fitness_equipment",
    "FloorB": "floor",
    "FoldingDoor": "door",
    "Handle": "door",
    "HouseWallB": "wall",
    "KitchenCabinet": "cabinet",
    "KitchenTable": "table",
    "KitchenUtensils": "decoration",
    "LightC": "lamp",
    "NightStand": "nightstand",
    "Portrait": "painting",
    "Rangehood": "appliance",
    "ReadingDesk": "desk",
    "Refrigerator": "appliance",
    "RoomCeiling": "ceiling",
    "RoomWall": "wall",
    "RoomWindow": "window",
    "SeasoningBox": "decoration",
    "SecurityCamera": "decoration",
    "ShoeRack": "cabinet",
    "Sofa": "sofa",
    "Tablet": "decoration",
    "Tableware": "decoration",
    "Trash": "trashcan",
    "TV": "tv",
    "TVCabinet": "cabinet",
    "Vase": "decoration",
    "Wardrobe": "wardrobe",
}


def label_for_model(model_name):
    """Longest-prefix match of a world model name to a label id (None if unknown)."""
    best = None
    for prefix, label in MODEL_TO_LABEL.items():
        if model_name.startswith(prefix) and (best is None or len(prefix) > len(best[0])):
            best = (prefix, label)
    return None if best is None else NAME_TO_ID[best[1]]
