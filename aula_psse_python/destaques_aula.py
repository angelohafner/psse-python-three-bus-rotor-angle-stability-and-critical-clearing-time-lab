"""Visual cues keyed to phrases in the English narration."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Cue:
    phrase: str
    rows: tuple[int, ...] = ()
    parts: tuple[str, ...] = ()
    plot: str = ""
    formula: bool = False
    note: bool = False
    state: str = ""


CUES = (
    (
        Cue("these two generators", parts=("g1", "g2")),
        Cue("three-phase short circuit", parts=("fault", "bus102"), state="durante_falta"),
        Cue("build this network", parts=("bus101", "bus102", "bus201"), state="pre_falta"),
        Cue("fault on bus one oh two", parts=("fault", "bus102"), state="durante_falta"),
        Cue("rotor angles", parts=("g1", "g2")),
    ),
    (
        Cue("PowerShell", (0,)),
        Cue("Python three eleven", (0,)),
        Cue("Check the version", (1,)),
        Cue("NumPy and Matplotlib", (3,)),
    ),
    (
        Cue("installed release", (0,)),
        Cue("P S S P Y", (1,)),
        Cue("bus table", (3,)),
        Cue("zero return code", (5,)),
        Cue("checked function", (3, 5)),
        Cue("execution log", note=True),
    ),
    (
        Cue("empty case", (0, 1)),
        Cue("hundred M V A base", parts=("base",), formula=True),
        Cue("three bus records", (3, 4, 5, 6)),
        Cue("Bus one oh one", (3,), ("bus101",)),
        Cue("P V generator", (3,), ("g1",)),
        Cue("one oh two", (4,), ("bus102", "fault")),
        Cue("Bus two oh one", (5,), ("bus201", "g2")),
        Cue("two hundred thirty kilovolts", (8, 9), ("base",), formula=True),
    ),
    (
        Cue("Plant data", (1, 2)),
        Cue("regulated voltage", (2,), ("bus101", "bus201")),
        Cue("Machine data", (3,), ("g1", "g2")),
        Cue("G one", (3,), ("g1", "bus101")),
        Cue("G two", (3,), ("g2", "bus201")),
        Cue("load data", (5, 8), ("load",)),
        Cue("hundred forty megawatts and twenty-five megavars", (7,), ("load",), formula=True),
    ),
    (
        Cue("bus one oh one to bus one oh two", (0,), ("line101_102",)),
        Cue("bus one oh two to bus two oh one", (1,), ("line102_201",)),
        Cue("direct line", (2,), ("line101_201",)),
        Cue("circuit I D and the reactance", (0, 1, 2, 4, 6)),
    ),
    (
        Cue("Newton power flow", (0,)),
        Cue("converged", (1,)),
        Cue("generators share the active load", (7, 8, 9), ("g1", "g2", "load")),
        Cue("generator bus voltages", (7, 8, 9), ("bus101", "bus201")),
        Cue("Save the solved case", (2,)),
        Cue("export the raw data", (3, 4)),
        Cue("reopen the exported file", (5,)),
    ),
    (
        Cue("Convert the load", (0, 1, 2), ("load",)),
        Cue("convert the generators", (3,), ("g1", "g2")),
        Cue("Order", (4,)),
        Cue("factor", (5,)),
        Cue("solve that network", (6,)),
        Cue("classical machine models from the generated D Y R file", (8, 9), ("g1", "g2")),
        Cue("inertia and damping", parts=("g1", "g2"), formula=True),
    ),
    (
        Cue("rotor angles and speeds", (0, 1, 2), ("g1", "g2")),
        Cue("electrical powers", (0,), ("g1", "g2")),
        Cue("voltage at the fault bus", (4,), ("bus102",)),
        Cue("Save them in a snapshot", (5,)),
        Cue("restore that snapshot", (8,)),
        Cue("converted case", (7,)),
        Cue("dot out file", (9,)),
    ),
    (
        Cue("one second", (1,), formula=True),
        Cue("three-phase short circuit", (0,), ("fault",)),
        Cue("bus one oh two", (0,), ("bus102", "fault")),
        Cue("fault duration", (4, 5), formula=True),
        Cue("clearing time", (6,), formula=True),
        Cue("both lines incident", parts=("line101_102", "line102_201")),
        Cue("direct route", parts=("line101_201",)),
    ),
    (
        Cue("fault time", (0, 1), state="pre_falta"),
        Cue("actual start time", (2,)),
        Cue("Apply the solid fault", (3, 4), ("fault", "bus102"), state="durante_falta"),
        Cue("advance to the clearing time", (6, 7)),
        Cue("actual clearing time", (8,)),
        Cue("Clear the fault", (9,), ("fault",)),
        Cue("trip bus one oh two", (10,), ("bus102", "line101_102", "line102_201"), state="pos_falta"),
    ),
    (
        Cue("two open sections", parts=("line101_102", "line102_201")),
        Cue("direct line", parts=("line101_201",)),
        Cue("G one and G two", parts=("g1", "g2")),
        Cue("load stays connected", parts=("load", "bus201")),
        Cue("branch status zero", (0, 1, 2), ("line101_102", "line102_201")),
        Cue("one for the direct line", (5, 6, 7), ("line101_201",)),
        Cue("fifteen seconds", (9,)),
    ),
    (
        Cue("PowerShell command", (0,)),
        Cue("fresh output folder", (0,)),
        Cue("two results", (3, 4)),
        Cue("two hundred eighty millisecond", (3,)),
        Cue("five hundred thirty millisecond", (4,)),
    ),
    (
        Cue("dot out", (1,)),
        Cue("Dyntools", (0, 1)),
        Cue("Subtract the two rotor angles", (3,), formula=True),
        Cue("unwrap the difference", (4,), formula=True),
        Cue("full turn", (4,), note=True),
        Cue("both individual angles", (3,)),
        Cue("export the arrays to C S V", (5,)),
    ),
    (
        Cue("shaded fault intervals", plot="fault_bands"),
        Cue("two hundred eighty milliseconds", plot="stable_title"),
        Cue("relative angle swings and settles", plot="stable_curve"),
        Cue("five hundred thirty milliseconds", plot="unstable_title"),
        Cue("separation keeps growing", plot="unstable_curve"),
        Cue("this dot", plot="pole_slip"),
        Cue("first pole slip", plot="pole_slip"),
    ),
    (
        Cue("one stable fault duration", (0,)),
        Cue("one unstable duration", (1,)),
        Cue("Test the midpoint", (2,), formula=True),
        Cue("fine integration step", (3,)),
        Cue("midpoint estimate", (2,), formula=True),
    ),
    (
        Cue("stable case C S V", (0,)),
        Cue("relative rotor angle against time", (1,)),
        Cue("save the figure", (2,)),
        Cue("J S O N summary", (4,)),
        Cue("clearing-time estimate", (5,)),
        Cue("engineering report", note=True),
    ),
    (
        Cue("report builder", (0,)),
        Cue("H T M L file", (2,)),
        Cue("solved voltages", (2,)),
        Cue("rotor curves", (3,)),
        Cue("clearing-time bracket", (4,)),
        Cue("angle plot and sweep plot", (3, 4)),
    ),
    (
        Cue("fault on bus one oh two", parts=("fault", "bus102")),
        Cue("three hundred eighty milliseconds", (4, 8)),
        Cue("four hundred thirty milliseconds", (4, 9)),
        Cue("Run both", (6,)),
        Cue("new directory", (2, 5)),
        Cue("stable and unstable results", (8, 9)),
        Cue("two durations closer to the boundary", (4,)),
    ),
)
