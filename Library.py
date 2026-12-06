steane_gauge_generators = [
    "XXXXIII",
    "IXXIXXI",
    "IIXXIXX",
]

steane_subsystem_generators = [
    "ZZZZIII",
    "IZZIZZI",
    "IIZZIZZ",
]

steane = {
    "label": (7,1,3),
    "stabilizer_tableau": steane_gauge_generators + steane_subsystem_generators
}

tot_gauge_generators = [
    "IIZIIZIZII",
    "IIZZIIIIZI",
    "IZZIIIIIIZ",
]

tot_subsystem_generators = [
    "XXXXIIIXII",
    "IXXIXXIIXI",
    "IIXXIXXIIX",
    "ZZZZIIIIII",
    "IZZIZZIIII",
    "IIZZIZZIII",
]

ten_one_two = {
    "label": (10,1,2),
    "stabilizer_tableau": tot_subsystem_generators + tot_gauge_generators
}

reed_muller = {
    "label": (15,1,3),
    "stabilizer_tableau": [
        "ZZIZIIZIIIIIIII",
        "ZZIIZZIIIIIIIII",
        "ZZIIIIIZIIZIIII",
        "ZZIIIIIIZZIIIII",
        "ZZIIIIIIIIIZIIZ",
        "ZZIIIIIIIIIIZZI",
        "ZIZZIZIIIIIIIII",
        "ZIZIIIIZIZIIIII",
        "ZIZIIIIIIIIZIZI",
        "ZIIZIIIZIIIIZII",
        "IIIIIIIXXXXXXXX",
        "IIIXXXXIIIIXXXX",
        "IXXIIXXIIXXIIXX",
        "XIXIXIXIXIXIXIX",
    ]
}