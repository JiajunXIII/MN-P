"""Shared paper constants. Safe to import without Torch, even for table assembly."""

SEEDS = (3407, 3411, 3417)
MAIN_SYSTEMS = ("mn-p-aasist", "m0-aasist", "mn-p-nes2net", "m0-nes2net")
BASELINE_SYSTEMS = ("fad", "w2v2-aasist-csam", "xls-r-sls", "w2v2-nes2net")
SMALL_SYSTEMS = ("m0", "mn-p", "mn-s")
RUNTIME_SHA256 = "e3a9b84be1284862b6b4bbfbe6436fd2adab1ebbcaaec072b6760a63fcbc9fb0"
PAPER_FILES = {
    "manifest.csv": "6e8ae6709fbb1d6de14925c41fda7c3cab80aeb6af8d13366ab9b4c4d069c5d6",
    "b2.npy": "cbd002bd6b307db23e01260bed415947219ad8c18ad5f4bd6fb4f17671347afe",
}
SMALL_ROSTER_HASH = {
    3407: "43cf5ad85cc77d7e2bf49f38450a2b2b5e45ffe47569f29f6681023678990bc9",
    3411: "da92233fc8b37f148029c15d3e7955d5db8a38b12d33db90f5016cfc5773f5d7",
    3417: "3ce575c74c2c4c0f2518fdd99064c046b4957951696a4f378e1007ff4964e4ee",
}
SPACES = (
    ("B1", "b1_lfcc", 120),
    ("B2-CB", "b2_crossband", 324),
    ("B2-NV", "b2_demucs_no_vocals_fp_normal", 127),
    ("B2-XV", "b2_demucs_relation_fp_normal", 27),
    ("B2-V", "b2_demucs_vocals_fp_normal", 127),
    ("B3", "b3_phase_groupdelay", 200),
    ("B4", "b4_sourcefilter", 189),
    ("B4-NV", "b4_demucs_no_vocals_sourcefilter_normal", 189),
    ("B4-XV", "b4_demucs_relation_sourcefilter_normal", 38),
    ("B4-V", "b4_demucs_vocals_sourcefilter_normal", 189),
    ("B5", "b5_encodec_x_codecresidual", 72),
    ("B6", "b6_xlsr_hierarchical_pca256", 256),
)
B2_NAME = next(name for code, name, _ in SPACES if code == "B2-NV")
SCREEN_COUNTS = {"test_rows": 190845, "cu_rows": 48603, "source_rows": 36486}
