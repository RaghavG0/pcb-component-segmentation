import os


def public_subset(dslr, step=14):
    out = []
    for i in range(1, 166, step):
        p = os.path.join(dslr, f"pcb{i}", "rec1.jpg")
        if os.path.exists(p):
            out.append((f"pcb{i}_rec1", p))
    return out
