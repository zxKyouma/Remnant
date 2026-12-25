"""Groups of brain areas in the second dataset, from the names of the Allen atlas."""

GROUPS = {
    "Other frontal": ("orbital", "insular", "prelimbic", "infralimbic", "cingulate"),
    "Striatum": ("caudoputamen", "accumbens", "pallid"),
    "Thalamus": ("thalam",),
    "Midbrain": (
        "midbrain",
        "collicul",
        "substantia nigra",
        "red nucleus",
        "periaqueductal",
        "tegmental",
    ),
    "Hindbrain": ("medulla", "pons", "pontine", "reticular", "facial", "gigantocell", "parvicell"),
}
NAMES = ("ALM", *GROUPS)


def group_of(annotation, target):
    """Group of an atlas annotation, or None. `target` is the area the probe was aimed at.

    ALM has no name in the atlas: it is the motor cortex on probes aimed at ALM.
    """
    name = annotation.lower()
    if "motor area" in name or "frontal pole" in name:
        return "ALM" if "ALM" in target else None
    for group, words in GROUPS.items():
        if any(word in name for word in words):
            if group == "Thalamus" and "hypothal" in name:
                continue
            return group
    return None
