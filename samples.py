import graphviz
import bvector

SAMPLE_BITMAPS = {
    "0": [
"""\
 -
| |

| |
 -
"""],
"1": [
"""\

  |

  |

""",
"""\

 /|

  |

"""],
"2": [
"""\
 -
  |
 -
|
 -
""",
"""\
 -
  |

 /
 -
""",
"""\
 -
| |

 /
 -
""" ],
"3": [
"""\
 -
  |
 -
  |
 -
""",
"""\
 -
 /
 -
 /

"""],
"4": [
"""\

| |
 -
  |

""",
"""\

 /|
 -
  |

""" ],
"5": [
"""\
 -
|
 -
  |
 -
""",
"""\
 -
|
 -
 /

"""],
"6": [
"""\
 -
|
 -
| |
 -
""",
"""\

 /
 -
| |
 -
"""],
"7": [
"""\
 -
  |

  |

""",
"""\
 -
| |

  |

""",
"""\
 -
  |

 /

""",
"""\
 -
| |

 /

"""],
"8": [
"""\
 -
| |
 -
| |
 -
"""],
"9": [
"""\
 -
| |
 -
  |
 -
""",
"""\
 -
| |
 -
 /

"""],
}

PATTERN = """\
 -
|/|
 -
|/|
 -
"""

SAMPLES = { tag:
            [
                bvector.BVector.from_pattern2d(PATTERN, bitmap)
                for bitmap in bitmaps
            ]
            for tag, bitmaps in SAMPLE_BITMAPS.items()
          }

def similarity(g, samples):
    mindist = [ (x, min(len(samples[x] - samples[y])
                        for y in samples if x != y))
                for x in samples ]
    for x in samples:
        stem = x.rstrip("abcd")
        with g.subgraph(name=f"cluster_{stem}") as c:
            c.node(x)
    for i in range(len(mindist)):
        x, min_d = mindist[i]
        for j in range(i + 1, len(mindist)):
                y, _ = mindist[j]
                if len(samples[x] - samples[y]) == min_d:
                    g.edge(x, y, label=str(min_d))

def decision_tree(g, samples, bits, parent, alt):
    if not samples:
        return
    if len(samples) == 1:
        x, = samples
        g.edge(parent, x, color=alt)
        return
    min_balance = len(samples)
    min_bit = None
    min_left = None
    min_right = None
    for b in bits:
        left = { x: v for x, v in samples.items() if v[b] }
        right = { x: v for x, v in samples.items() if not v[b] }
        balance = abs(len(left) - len(right))
        if balance <= min_balance:
            min_balance = balance
            min_bit = b
            min_left = left
            min_right = right
    next_bits = bits - {min_bit}
    next_parent = f"{parent}_{alt}_{min_bit}"
    g.node(next_parent, label=str(min_bit), color="blue")
    g.edge(parent, next_parent, color=alt)
    decision_tree(g, min_left, next_bits, next_parent, "green")
    decision_tree(g, min_right, next_bits, next_parent, "red") 

def alt_decision_tree(g, samples, bits, parent, alt):
    if not samples:
        return
    if len(samples) == 1:
        x, = samples
        g.edge(parent, x, color=alt)
        return
    b, *_ = bits
    left = { x: v for x, v in samples.items() if v[b] }
    right = { x: v for x, v in samples.items() if not v[b] }
    next_bits = bits - {b}
    next_parent = f"{parent}_{alt}_{b}"
    g.node(next_parent, label=str(b), color="blue")
    g.edge(parent, next_parent, color=alt)
    alt_decision_tree(g, left, next_bits, next_parent, "green")
    alt_decision_tree(g, right, next_bits, next_parent, "red") 

def show_weights(samples, n_bits):
    print(7 * " ", end="")
    for x in samples:
        print(f"{x:8s}", end="")
    print("")
    for i in range(n_bits):
        print(f"{i:8d}", end="")
        n1 = len([x for x in samples if samples[x][i]])
        n0 = len(samples) - n1
        p1 = 1 / n1
        p0 = 1 / n0
        for x in samples:
            print(f"{p1 if samples[x][i] else -p0:8.3f}", end="")
        print("")
