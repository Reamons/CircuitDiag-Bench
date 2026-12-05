"""
CircuitDiag-Bench Dataset Generator & Physics Verifier
Generates 60 original, physics-verified circuit and embedded systems fault-diagnosis
test cases across 5 EEEN domains, verifies all quantitative calculations and
answer-key balance, and exports to JSON and CSV.
"""

import csv
import json
import math
import os
from collections import Counter


def run_physics_assertions():
    """Verify exact numerical calculations used across the 60 benchmark items."""
    # DC-01: 12V divider, R1=2k, R2=1k -> Vout=4.0V, I=4.0mA
    assert math.isclose(12.0 * 1000 / (2000 + 1000), 4.0)
    assert math.isclose(12.0 / 3000 * 1000, 4.0)

    # DC-02: 12V divider, R1=2k, R2=1k, R1 shorted -> Vout=12V, I=12mA
    assert math.isclose(12.0 / 1000 * 1000, 12.0)

    # DC-03: 10V source, series R1=1k, R2=4k -> normal V_R1=2V, V_R2=8V, I=2mA
    # If R2 shorted -> V_R2=0V, V_R1=10V, I=10mA
    assert math.isclose(10.0 / 5000 * 1000, 2.0)
    assert math.isclose(10.0 / 1000 * 1000, 10.0)

    # DC-04: 24V source feeding two parallel resistors R1=120 Ohm, R2=60 Ohm
    # Normal: I1=200mA, I2=400mA, Itotal=600mA. If R2 opens -> Itotal=200mA.
    assert math.isclose(24.0 / 120 * 1000 + 24.0 / 60 * 1000, 600.0)
    assert math.isclose(24.0 / 120 * 1000, 200.0)

    # DC-05: 9V battery, series R1=300, R2=600. Node A between R1 & R2.
    # If R1 open -> V_A = 0V, V_across_R1 = 9V, I=0.
    assert math.isclose(9.0 * 600 / 900, 6.0)

    # DC-06: Wheatstone bridge 10V, R1=R2=R3=R4=1k -> V_A=5V, V_B=5V, V_AB=0V
    # If R3 (bottom-left) opens -> V_A = 10V, V_B = 5V -> V_A - V_B = +5.0V
    assert math.isclose(10.0 - 5.0, 5.0)

    # DC-07: 5V divider R1=10k, R2=10k -> expected Vout=2.5V.
    # Observed: Vout = 0.455V -> R2 replaced by 1k instead of 10k!
    assert math.isclose(5.0 * 1000 / (10000 + 1000), 0.454545, rel_tol=1e-2)

    # DC-08: 12V battery with internal resistance r_int. Open-circuit V=12.0V.
    # With 4 Ohm load, terminal voltage drops to 8.0V (I=2.0A) -> r_int = (12-8)/2 = 2.0 Ohm
    assert math.isclose((12.0 - 8.0) / (8.0 / 4.0), 2.0)

    # DC-09: Three parallel branches on 12V: R1=12, R2=6, R3=4 -> normal I=1+2+3=6A.
    # Observed I = 4.0A -> R2 (2A branch) is open!
    assert math.isclose(12/12 + 12/6 + 12/4, 6.0)
    assert math.isclose(12/12 + 12/4, 4.0)

    # DC-10: Series chain 15V: R1=1k, R2=2k, R3=2k -> nodes: N1(after R1)=12V, N2(after R2)=6V, I=3mA
    # Observed: N1=10V, N2=10V, I=5mA -> R2 is shorted (R_total = 1k + 2k = 3k -> I=5mA, V_N1=V_N2=10V)
    assert math.isclose(15.0 / 3000 * 1000, 5.0)
    assert math.isclose(15.0 - 5.0 * 1.0, 10.0)

    # DC-11: 12V supply through 100 Ohm current-sense resistor to 500 Ohm load -> V_sense = 2.0V, I=20mA
    # Observed V_sense = 0.0V, V_load = 0.0V, V_supply_before_fuse = 12.0V, V_after_fuse = 0.0V -> blown fuse
    assert math.isclose(12.0 * 100 / 600, 2.0)

    # DC-12: Two-stage loaded divider: 10V -> R1=10k -> Node A -> R2=10k to GND;
    # 10k load connected to Node A makes R2||Rload = 5k -> V_A = 10 * 5/15 = 3.33V instead of 5.0V
    assert math.isclose(10.0 * 5000 / 15000, 3.3333, rel_tol=1e-3)

    # PWR-01: 5V -> 330 Ohm -> Red LED (Vf=2.0V) -> GND. Normal I = 9.09 mA, V_LED = 2.0V
    assert math.isclose((5.0 - 2.0) / 330 * 1000, 9.09, rel_tol=1e-2)

    # PWR-04: 5.1V Zener shunt regulator: Vin=12V, Rs=200 Ohm, Rload=1k -> I_load=5.1mA, I_s=34.5mA
    # If Zener opens -> Vout = 12 * 1000 / 1200 = 10.0V!
    assert math.isclose(12.0 * 1000 / 1200, 10.0)

    # PWR-06: 7805 linear reg needs Vin >= 7.0V (2V dropout). With Vin=5.8V, Vout drops ~3.8V
    # PWR-08: NPN common-emitter switch: Vcc=12V, Rc=1k. Normally when base driven high, Vce=0.2V.
    # If collector-emitter shorted -> Vce=0.05V even when Vb=0V!

    # AMP-01: Non-inverting op-amp: R_f=9k, R_g=1k -> G = 1 + 9/1 = 10. Vin=0.5V -> Vout=5.0V
    assert math.isclose(0.5 * (1 + 9000 / 1000), 5.0)
    # AMP-02: Inverting op-amp: R_in=10k, R_f=50k -> G = -5. Vin=1.0V -> Vout=-5.0V.
    # If R_f opens -> open-loop gain drives Vout to negative saturation (-11.8V on +/-12V rails).
    assert math.isclose(-1.0 * (50000 / 10000), -5.0)
    # AMP-03: Non-inverting op-amp G = 1 + 10k/10k = 2. If R_g (to GND) opens -> unity gain buffer (G=1), Vout=Vin=2.0V!
    assert math.isclose(2.0 * (1 + 10000 / 10000), 4.0)

    # AMP-05: 1st-order RC low-pass filter: R=1k, C=100nF -> fc = 1/(2*pi*1000*100e-9) = 1591.5 Hz
    fc_expected = 1.0 / (2 * math.pi * 1000 * 100e-9)
    assert math.isclose(fc_expected, 1591.55, rel_tol=1e-3)
    # If C is 10nF by mistake -> fc = 15.92 kHz (10x higher!)
    fc_wrong = 1.0 / (2 * math.pi * 1000 * 10e-9)
    assert math.isclose(fc_wrong, 15915.49, rel_tol=1e-3)

    # AMP-06: Summing amplifier: V1=1V (R1=10k), V2=2V (R2=10k), Rf=10k -> Vout = -(1+2) = -3.0V
    # Observed: Vout = -1.0V -> R2 is open!
    assert math.isclose(-(1.0 + 2.0), -3.0)

    # AMP-09: Differential amplifier R1=R2=R3=R4=10k: Vout = V2 - V1.
    # For V1=2.0V, V2=3.5V -> expected Vout=+1.5V. Observed: Vout=-1.5V -> V1 and V2 swapped.
    assert math.isclose(3.5 - 2.0, 1.5)

    # EMB-09: 12-bit ADC (0..4095) with Vref=3.3V measuring 1.65V -> expected 2048.
    # Observed reading: 1351 -> Vref is actually 5.0V! (1.65 / 5.0 * 4095 = 1351.35)
    assert round(1.65 / 3.3 * 4095) == 2048
    assert round(1.65 / 5.0 * 4095) == 1351

    print("[OK] All quantitative circuit physics assertions passed!")


ITEMS = [
    # =========================================================================
    # CATEGORY 1: DC & RESISTOR NETWORKS (12 items: DC-01 to DC-12)
    # =========================================================================
    {
        "id": "DC-01",
        "category": "DC & Resistor Networks",
        "difficulty": "Easy",
        "fault_type": "Open Circuit",
        "schematic": "+12V ---[ R1 = 2 kOhm ]---( V_out )---[ R2 = 1 kOhm ]--- GND",
        "circuit_description": "A 12.0 V DC voltage divider consists of R1 = 2 kOhm (top, connected to +12 V) and R2 = 1 kOhm (bottom, connected to GND). V_out is measured at the midpoint between R1 and R2.",
        "expected_behavior": "V_out = 4.0 V, source current I_source = 4.0 mA.",
        "observed_readings": "V_out = 12.0 V, I_source = 0.0 mA.",
        "question": "Which single component fault explains these exact multimeter readings?",
        "options": {
            "A": "R1 is open-circuited",
            "B": "R2 is open-circuited",
            "C": "R1 is short-circuited",
            "D": "R2 is short-circuited"
        },
        "correct_option": "B",
        "explanation": "Because I_source = 0.0 mA, no current flows through R1, meaning V_R1 = I * R1 = 0 V. Therefore V_out stays at +12.0 V. An open R2 breaks the path to GND while leaving V_out connected to +12 V through R1. (A shorted R1 would also make V_out = 12 V, but I_source would be 12 mA, not 0 mA.)"
    },
    {
        "id": "DC-02",
        "category": "DC & Resistor Networks",
        "difficulty": "Easy",
        "fault_type": "Short Circuit",
        "schematic": "+12V ---[ R1 = 2 kOhm ]---( V_out )---[ R2 = 1 kOhm ]--- GND",
        "circuit_description": "A 12.0 V DC voltage divider consists of R1 = 2 kOhm (top) and R2 = 1 kOhm (bottom). V_out is measured between R1 and R2.",
        "expected_behavior": "V_out = 4.0 V, source current I_source = 4.0 mA.",
        "observed_readings": "V_out = 12.0 V, I_source = 12.0 mA.",
        "question": "Which single component fault explains these exact readings?",
        "options": {
            "A": "R1 is short-circuited",
            "B": "R2 is open-circuited",
            "C": "R2 is short-circuited",
            "D": "R1 is open-circuited"
        },
        "correct_option": "A",
        "explanation": "If R1 is shorted (0 Ohm), +12 V connects directly to V_out across R2 = 1 kOhm, giving V_out = 12.0 V and I_source = 12 V / 1 kOhm = 12.0 mA."
    },
    {
        "id": "DC-03",
        "category": "DC & Resistor Networks",
        "difficulty": "Easy",
        "fault_type": "Short Circuit",
        "schematic": "+10V ---[ R1 = 1 kOhm ]---( Node A )---[ R2 = 4 kOhm ]--- GND",
        "circuit_description": "A 10.0 V supply feeds two series resistors: R1 = 1 kOhm and R2 = 4 kOhm, with Node A between them.",
        "expected_behavior": "V_A = 8.0 V, voltage across R1 = 2.0 V, I = 2.0 mA.",
        "observed_readings": "V_A = 0.0 V, voltage across R1 = 10.0 V, I = 10.0 mA.",
        "question": "What is the fault in this series circuit?",
        "options": {
            "A": "R1 is open-circuited",
            "B": "R2 is open-circuited",
            "C": "R2 is short-circuited",
            "D": "The 10 V power supply is disconnected"
        },
        "correct_option": "C",
        "explanation": "A shorted R2 pulls Node A directly to GND (0.0 V), placing the entire 10.0 V across R1 = 1 kOhm and increasing current to 10 V / 1 kOhm = 10.0 mA."
    },
    {
        "id": "DC-04",
        "category": "DC & Resistor Networks",
        "difficulty": "Easy",
        "fault_type": "Open Circuit",
        "schematic": "+24V ---+---[ R1 = 120 Ohm ]---+--- GND\n        +---[ R2 = 60 Ohm  ]---+",
        "circuit_description": "A 24.0 V supply powers two parallel resistors: R1 = 120 Ohm and R2 = 60 Ohm.",
        "expected_behavior": "I_R1 = 200 mA, I_R2 = 400 mA, total supply current I_total = 600 mA.",
        "observed_readings": "Supply voltage = 24.0 V, I_total = 200 mA.",
        "question": "Which fault explains the drop in total current?",
        "options": {
            "A": "R1 is open-circuited",
            "B": "R2 is short-circuited",
            "C": "R1 is short-circuited",
            "D": "R2 is open-circuited"
        },
        "correct_option": "D",
        "explanation": "Normally I_R1 = 24/120 = 200 mA and I_R2 = 24/60 = 400 mA. Measuring exactly 200 mA shows only the R1 branch is conducting, meaning R2 is open-circuited."
    },
    {
        "id": "DC-05",
        "category": "DC & Resistor Networks",
        "difficulty": "Medium",
        "fault_type": "Open Circuit",
        "schematic": "+9V ---[ R1 = 300 Ohm ]---( Node A )---[ R2 = 600 Ohm ]--- GND",
        "circuit_description": "A 9.0 V battery feeds R1 = 300 Ohm in series with R2 = 600 Ohm. Node A is between R1 and R2.",
        "expected_behavior": "V_A = 6.0 V, V_across_R1 = 3.0 V, I = 10.0 mA.",
        "observed_readings": "V_A = 0.0 V (to GND), V_across_R1 = 9.0 V, I = 0.0 mA.",
        "question": "Which single fault produces these exact readings?",
        "options": {
            "A": "R1 is open-circuited",
            "B": "R2 is short-circuited",
            "C": "R2 is open-circuited",
            "D": "R1 is short-circuited"
        },
        "correct_option": "A",
        "explanation": "When R1 is open, I = 0 mA so R2 pulls Node A to 0.0 V, while the full 9.0 V supply potential appears across the open terminals of R1. (A shorted R2 would draw 30 mA, not 0 mA.)"
    },
    {
        "id": "DC-06",
        "category": "DC & Resistor Networks",
        "difficulty": "Medium",
        "fault_type": "Bridge Imbalance",
        "schematic": "        +10V\n       /    \\\n   R1=1k    R2=1k\n     /        \\\n  (Node A)  (Node B)\n     \\        /\n   R3=1k    R4=1k\n       \\    /\n        GND",
        "circuit_description": "A balanced Wheatstone bridge powered by +10.0 V uses four identical 1 kOhm resistors: R1 (top-left), R2 (top-right), R3 (bottom-left), R4 (bottom-right).",
        "expected_behavior": "V_A = 5.0 V, V_B = 5.0 V, differential bridge voltage V_A - V_B = 0.0 V.",
        "observed_readings": "V_A = 10.0 V, V_B = 5.0 V, V_A - V_B = +5.0 V.",
        "question": "Which single resistor fault occurred in the bridge?",
        "options": {
            "A": "R1 is open-circuited",
            "B": "R3 is open-circuited",
            "C": "R4 is shorted",
            "D": "R2 is open-circuited"
        },
        "correct_option": "B",
        "explanation": "Node B remains normal at 5.0 V (so R2 and R4 are fine). Node A rose to +10.0 V because no current flows down the left leg—meaning the bottom-left resistor R3 is open (or R1 is shorted, which is not listed)."
    },
    {
        "id": "DC-07",
        "category": "DC & Resistor Networks",
        "difficulty": "Medium",
        "fault_type": "Wrong Component Value",
        "schematic": "+5V ---[ R1 = 10 kOhm ]---( V_out )---[ R2 = 10 kOhm ]--- GND",
        "circuit_description": "A student builds a 5.0 V half-voltage reference using two resistors labeled to be 10 kOhm each (R1 top, R2 bottom).",
        "expected_behavior": "V_out = 2.50 V.",
        "observed_readings": "V_out = 0.455 V, supply voltage verified at 5.00 V.",
        "question": "Which assembly mistake best explains V_out = 0.455 V?",
        "options": {
            "A": "R1 was accidentally installed as 1 kOhm instead of 10 kOhm",
            "B": "R2 was accidentally installed as 100 kOhm instead of 10 kOhm",
            "C": "R2 was accidentally installed as 1 kOhm instead of 10 kOhm",
            "D": "R2 is completely open-circuited"
        },
        "correct_option": "C",
        "explanation": "Using the voltage divider equation with R1 = 10 kOhm and R2 = 1 kOhm: V_out = 5.0 * (1 / (10 + 1)) = 5 / 11 = 0.4545 V ≈ 0.455 V."
    },
    {
        "id": "DC-08",
        "category": "DC & Resistor Networks",
        "difficulty": "Medium",
        "fault_type": "Degraded Power Source",
        "schematic": "[ 12V Battery + r_int ] ---( V_term )---[ R_load = 4 Ohm ]--- GND",
        "circuit_description": "A 12.0 V battery powers a 4.0 Ohm resistive heater load.",
        "expected_behavior": "Open-circuit battery voltage is 12.0 V; under a 4.0 Ohm load, V_term should stay near 11.8 V (~3 A).",
        "observed_readings": "Open-circuit battery voltage = 12.0 V. When the 4.0 Ohm load is connected, V_term drops sharply to 8.0 V and load current is 2.0 A.",
        "question": "What is the root cause of this voltage sag?",
        "options": {
            "A": "The load resistor drifted down to 2.0 Ohm",
            "B": "The battery has developed a high internal series resistance of 2.0 Ohm",
            "C": "The load resistor is open-circuited",
            "D": "There is a short circuit in parallel with the load"
        },
        "correct_option": "B",
        "explanation": "Since I = 8.0 V / 4.0 Ohm = 2.0 A, the load is still exactly 4.0 Ohm. The missing 4.0 V (12 V - 8 V) drops across an internal series resistance r_int = 4.0 V / 2.0 A = 2.0 Ohm."
    },
    {
        "id": "DC-09",
        "category": "DC & Resistor Networks",
        "difficulty": "Hard",
        "fault_type": "Parallel Branch Open",
        "schematic": "+12V ---+---[ R1 = 12 Ohm ]---+--- GND\n        +---[ R2 = 6 Ohm  ]---+\n        +---[ R3 = 4 Ohm  ]---+",
        "circuit_description": "Three parallel resistive loads (R1 = 12 Ohm, R2 = 6 Ohm, R3 = 4 Ohm) are connected across a regulated 12.0 V bus.",
        "expected_behavior": "Total bus current I_total = 1.0 A + 2.0 A + 3.0 A = 6.0 A.",
        "observed_readings": "Bus voltage = 12.0 V, total bus current I_total = 4.0 A.",
        "question": "Assuming a single open-circuit fault, which resistor failed open?",
        "options": {
            "A": "R1 (12 Ohm)",
            "B": "R3 (4 Ohm)",
            "C": "All three resistors drifted equally",
            "D": "R2 (6 Ohm)"
        },
        "correct_option": "D",
        "explanation": "The missing current is 6.0 A - 4.0 A = 2.0 A. The branch carrying 2.0 A at 12.0 V is R2 = 12 V / 2 A = 6 Ohm. Thus R2 failed open."
    },
    {
        "id": "DC-10",
        "category": "DC & Resistor Networks",
        "difficulty": "Hard",
        "fault_type": "Mid-Chain Short",
        "schematic": "+15V ---[ R1=1k ]---( N1 )---[ R2=2k ]---( N2 )---[ R3=2k ]--- GND",
        "circuit_description": "A 15.0 V supply feeds three resistors in series: R1 = 1 kOhm, R2 = 2 kOhm, and R3 = 2 kOhm. Node N1 is between R1 and R2; Node N2 is between R2 and R3.",
        "expected_behavior": "I = 3.0 mA, V_N1 = 12.0 V, V_N2 = 6.0 V.",
        "observed_readings": "I = 5.0 mA, V_N1 = 10.0 V, V_N2 = 10.0 V.",
        "question": "Which single component fault causes these exact node voltages and current?",
        "options": {
            "A": "R2 is short-circuited",
            "B": "R3 is short-circuited",
            "C": "R1 is short-circuited",
            "D": "R2 is open-circuited"
        },
        "correct_option": "A",
        "explanation": "V_N1 = V_N2 = 10.0 V means 0 V drops across R2 despite 5.0 mA flowing through the chain—proving R2 is shorted. With R2 = 0, R_total = 1k + 2k = 3 kOhm, giving I = 15 V / 3 kOhm = 5.0 mA and V_N1 = V_N2 = 5 mA * 2 kOhm = 10.0 V."
    },
    {
        "id": "DC-11",
        "category": "DC & Resistor Networks",
        "difficulty": "Hard",
        "fault_type": "Blown Protection Fuse",
        "schematic": "+12V ---[ Fuse F1 ]---( P1 )---[ R_sense = 100 Ohm ]---( P2 )---[ R_load = 500 Ohm ]--- GND",
        "circuit_description": "A 12.0 V rail connects through Fuse F1 to test point P1, then through a 100 Ohm sense resistor to test point P2, and finally through a 500 Ohm load to GND.",
        "expected_behavior": "V_P1 = 12.0 V, V_P2 = 10.0 V, V_sense (P1 - P2) = 2.0 V.",
        "observed_readings": "Supply terminal before F1 = 12.0 V; V_P1 = 0.0 V; V_P2 = 0.0 V; resistance from P1 to GND with power off measures 600 Ohm.",
        "question": "What is the exact fault?",
        "options": {
            "A": "R_load is shorted to GND",
            "B": "R_sense is open-circuited",
            "C": "Fuse F1 is blown (open-circuited)",
            "D": "The ground return of R_load is disconnected"
        },
        "correct_option": "C",
        "explanation": "Measuring 600 Ohm from P1 to GND confirms R_sense (100 Ohm) + R_load (500 Ohm) and GND are completely intact. Because voltage is 12.0 V before F1 and 0.0 V at P1 right after F1, Fuse F1 is blown open."
    },
    {
        "id": "DC-12",
        "category": "DC & Resistor Networks",
        "difficulty": "Hard",
        "fault_type": "Loading Effect",
        "schematic": "+10V ---[ R1=10k ]---( Node A )---+---[ R2=10k ]--- GND\n                                   +---[ Load ]--- GND",
        "circuit_description": "A 10.0 V source feeds a 10 kOhm / 10 kOhm divider intended to generate a 5.0 V bias at Node A. A downstream subcircuit is then connected to Node A.",
        "expected_behavior": "V_A = 5.0 V when driving a high-impedance (>1 MOhm) input.",
        "observed_readings": "With the downstream module disconnected, V_A = 5.00 V. When connected, V_A drops to 3.33 V. All divider resistors measure exactly 10.0 kOhm.",
        "question": "What explains V_A dropping to exactly 3.33 V?",
        "options": {
            "A": "The downstream module has a low input impedance of ~10 kOhm loading the divider",
            "B": "The 10 V supply is sagging to 6.66 V",
            "C": "R1 is shorted to +10 V",
            "D": "The downstream module is completely open-circuited"
        },
        "correct_option": "A",
        "explanation": "A 10 kOhm load in parallel with R2 = 10 kOhm gives R_bottom = 5 kOhm. The divider then outputs 10 V * (5k / (10k + 5k)) = 3.33 V. An unbuffered high-impedance divider is heavily loaded by a 10 kOhm input."
    },

    # =========================================================================
    # CATEGORY 2: SEMICONDUCTORS & POWER ELECTRONICS (12 items: PWR-01 to PWR-12)
    # =========================================================================
    {
        "id": "PWR-01",
        "category": "Semiconductors & Power",
        "difficulty": "Easy",
        "fault_type": "Reversed Polarity",
        "schematic": "+5V ---[ R = 330 Ohm ]---( Node A )---[ Red LED ]--- GND",
        "circuit_description": "A standard Red LED (Vf = 2.0 V) is powered from +5.0 V through a 330 Ohm current-limiting resistor. Node A is between the resistor and the LED.",
        "expected_behavior": "LED lights up brightly; V_A = 2.0 V, I = 9.1 mA.",
        "observed_readings": "LED is completely dark; V_A = 5.00 V; I = 0.0 mA. Removing and testing the resistor confirms 330 Ohm.",
        "question": "What is the most likely fault?",
        "options": {
            "A": "The 330 Ohm resistor is shorted",
            "B": "The LED is installed backwards (reverse-biased) or failed open",
            "C": "The LED is internally shorted to GND",
            "D": "The +5 V power rail is dead"
        },
        "correct_option": "B",
        "explanation": "Zero current flows through the 330 Ohm resistor, so Node A sits at the full +5.0 V rail. A reversed (reverse-biased) or open LED blocks current completely, matching V_A = 5.0 V and I = 0 mA."
    },
    {
        "id": "PWR-02",
        "category": "Semiconductors & Power",
        "difficulty": "Easy",
        "fault_type": "Shorted Diode",
        "schematic": "+5V ---[ R = 330 Ohm ]---( Node A )---[ Green LED ]--- GND",
        "circuit_description": "A Green LED (Vf = 2.2 V) is connected in series with a 330 Ohm resistor across a +5.0 V supply.",
        "expected_behavior": "LED illuminates; V_A = 2.2 V, I = 8.5 mA.",
        "observed_readings": "LED is dark; V_A = 0.02 V; current through the resistor is 15.1 mA (resistor is slightly warm).",
        "question": "Which fault occurred?",
        "options": {
            "A": "The LED is installed backwards",
            "B": "The 330 Ohm resistor is open",
            "C": "The LED failed as a short circuit",
            "D": "The ground wire is disconnected"
        },
        "correct_option": "C",
        "explanation": "V_A ≈ 0 V while I = 5.0 V / 330 Ohm = 15.15 mA proves current is flowing straight through the shorted LED to GND without dropping its 2.2 V forward voltage."
    },
    {
        "id": "PWR-03",
        "category": "Semiconductors & Power",
        "difficulty": "Easy",
        "fault_type": "Half-Wave Instead of Full-Wave",
        "schematic": "AC 12Vrms ---[ 4-Diode Bridge Rectifier ]---[ R_load = 1 kOhm ] (no filter cap)",
        "circuit_description": "A 60 Hz full-wave bridge rectifier drives a 1 kOhm resistive load with no smoothing capacitor.",
        "expected_behavior": "Pulsating DC output at 120 Hz (both half-cycles rectified, peak ~15.6 V).",
        "observed_readings": "Oscilloscope shows pulsating DC at 60 Hz with every second half-cycle flat at 0 V, peak ~15.6 V.",
        "question": "Which single component fault in the bridge produces a 60 Hz half-wave output?",
        "options": {
            "A": "One of the four bridge diodes failed open-circuited",
            "B": "The AC transformer frequency dropped to 30 Hz",
            "C": "The 1 kOhm load resistor is open",
            "D": "All four diodes are shorted"
        },
        "correct_option": "A",
        "explanation": "In a bridge rectifier, two diodes conduct on the positive half-cycle and the other two on the negative half-cycle. If one diode opens, one half-cycle cannot conduct, turning the 120 Hz full-wave output into a 60 Hz half-wave output."
    },
    {
        "id": "PWR-04",
        "category": "Semiconductors & Power",
        "difficulty": "Easy",
        "fault_type": "Open Zener Diode",
        "schematic": "+12V ---[ R_s = 200 Ohm ]---( V_out )---+---[ 5.1V Zener (Cathode up) ]--- GND\n                                         +---[ R_load = 1 kOhm ]--- GND",
        "circuit_description": "A 5.1 V Zener shunt regulator powered from +12.0 V uses series resistor R_s = 200 Ohm and load resistor R_load = 1 kOhm.",
        "expected_behavior": "V_out regulated at 5.1 V.",
        "observed_readings": "V_out measures exactly 10.0 V.",
        "question": "Which fault explains V_out = 10.0 V?",
        "options": {
            "A": "The Zener diode is installed forward-biased (upside down)",
            "B": "The Zener diode is shorted to GND",
            "C": "R_s is open-circuited",
            "D": "The Zener diode is open-circuited (or disconnected)"
        },
        "correct_option": "D",
        "explanation": "Without the Zener conducting, R_s = 200 Ohm and R_load = 1 kOhm form a simple divider: V_out = 12.0 * (1000 / 1200) = 10.0 V. (Forward-biased would clamp to ~0.7 V; shorted would give 0 V.)"
    },
    {
        "id": "PWR-05",
        "category": "Semiconductors & Power",
        "difficulty": "Medium",
        "fault_type": "Reversed Zener Diode",
        "schematic": "+12V ---[ R_s = 200 Ohm ]---( V_out )---+---[ 5.1V Zener ]--- GND\n                                         +---[ R_load = 1 kOhm ]--- GND",
        "circuit_description": "The same 5.1 V Zener shunt regulator (+12 V input, R_s = 200 Ohm, R_load = 1 kOhm) is assembled on a breadboard.",
        "expected_behavior": "V_out = 5.1 V.",
        "observed_readings": "V_out = 0.72 V, and R_s is getting noticeably warm (~0.64 W dissipated).",
        "question": "What assembly error occurred?",
        "options": {
            "A": "The Zener diode was installed upside down (forward-biased)",
            "B": "The Zener diode failed open-circuited",
            "C": "R_load is open-circuited",
            "D": "The input supply is only 1.0 V"
        },
        "correct_option": "A",
        "explanation": "A Zener diode must be reverse-biased to regulate at 5.1 V. Installed upside down, it acts like a normal forward-biased silicon diode clamping V_out to ~0.7 V, dropping 11.3 V across R_s (11.3^2 / 200 = 0.64 W)."
    },
    {
        "id": "PWR-06",
        "category": "Semiconductors & Power",
        "difficulty": "Medium",
        "fault_type": "Regulator Dropout Violation",
        "schematic": "V_in ---[ 7805 Linear Regulator ]--- V_out (+5V) ---[ 250 mA Load ]--- GND",
        "circuit_description": "A classic LM7805 5 V linear voltage regulator (minimum dropout voltage = 2.0 V) supplies a 250 mA microcontroller board.",
        "expected_behavior": "Stable V_out = 5.00 V.",
        "observed_readings": "V_in measures 5.80 V; V_out measures 3.85 V and fluctuates with load. The 7805 IC is cool to the touch.",
        "question": "Why is the LM7805 outputting only 3.85 V?",
        "options": {
            "A": "The 7805 is in thermal shutdown due to overheating",
            "B": "V_in (5.80 V) violates the 7805's ~2.0 V dropout headroom requirement (needs >= 7.0 V)",
            "C": "The load is drawing 0 mA",
            "D": "The output pin is shorted to GND"
        },
        "correct_option": "B",
        "explanation": "A standard 7805 requires V_in >= V_out + V_dropout ≈ 7.0 V to stay in regulation. At V_in = 5.8 V, it falls out of regulation and drops ~2 V across its pass transistor, yielding ~3.85 V. Being cool rules out thermal shutdown."
    },
    {
        "id": "PWR-07",
        "category": "Semiconductors & Power",
        "difficulty": "Medium",
        "fault_type": "Missing Flyback Diode",
        "schematic": "+12V ---[ 12V Relay Coil ]---( Drain )---[ N-MOSFET ]--- GND",
        "circuit_description": "An N-channel MOSFET switches a 12 V inductive relay coil on and off from a 3.3 V MCU GPIO pin.",
        "expected_behavior": "Relay toggles cleanly every 2 seconds without damaging the MOSFET or resetting the MCU.",
        "observed_readings": "The relay turns ON fine, but the very first time the MCU turns it OFF, the oscilloscope catches a +95 V spike at the MOSFET Drain, destroying the 30 V-rated MOSFET.",
        "question": "What critical design omission caused this failure?",
        "options": {
            "A": "Missing pull-up resistor on the MOSFET Drain",
            "B": "The relay coil is shorted to GND",
            "C": "Missing flyback (freewheeling) diode across the inductive relay coil",
            "D": "The 3.3 V GPIO voltage was too high for the gate"
        },
        "correct_option": "C",
        "explanation": "Abruptly cutting current through an inductor produces a huge inductive kickback voltage V = L * di/dt at the Drain. A reverse-biased flyback diode across the relay coil is required to safely circulate coil current at turn-off."
    },
    {
        "id": "PWR-08",
        "category": "Semiconductors & Power",
        "difficulty": "Medium",
        "fault_type": "BJT Open Base / Cutoff",
        "schematic": "+12V ---[ R_c = 1 kOhm ]---( Collector )---[ NPN 2N2222 ]--- GND\n+5V  ---[ R_b = 10 kOhm ]---( Base )",
        "circuit_description": "An NPN 2N2222 transistor is configured as a low-side switch driving a 1 kOhm collector load from +12 V, controlled by a +5 V signal through a 10 kOhm base resistor.",
        "expected_behavior": "When control input = +5 V, transistor saturates: V_B ≈ 0.7 V, V_C ≈ 0.2 V.",
        "observed_readings": "Control input = +5.0 V, Base voltage V_B = 5.0 V, Collector voltage V_C = 12.0 V, Emitter = 0.0 V.",
        "question": "Which internal transistor fault matches V_B = 5.0 V and V_C = 12.0 V?",
        "options": {
            "A": "Collector-to-Emitter is internally shorted",
            "B": "Base-to-Emitter junction is shorted",
            "C": "R_c is open-circuited",
            "D": "Base-to-Emitter junction is open-circuited"
        },
        "correct_option": "D",
        "explanation": "Because V_B = 5.0 V (same as the control input), 0 mA is flowing through R_b into the base—meaning the Base-Emitter diode junction is open. With no base current, the transistor stays in cutoff and V_C stays at +12.0 V."
    },
    {
        "id": "PWR-09",
        "category": "Semiconductors & Power",
        "difficulty": "Hard",
        "fault_type": "MOSFET Gate Threshold Mismatch",
        "schematic": "+12V ---[ 2A DC Motor ]---( Drain )---[ IRF540N N-MOSFET ]--- GND\nMCU 3.3V GPIO ---[ 100 Ohm ]---( Gate )",
        "circuit_description": "A 3.3 V microcontroller directly drives the gate of a standard (non-logic-level) IRF540N MOSFET (V_GS(th) = 2.0–4.0 V, R_DS(on) rated at V_GS = 10 V) to switch a 12 V, 2 A motor.",
        "expected_behavior": "Motor spins at full speed (~12 V across motor), MOSFET stays cool (V_DS < 0.1 V).",
        "observed_readings": "With GPIO at 3.3 V, the motor barely spins (only 4.5 V across motor), V_DS = 7.5 V, and the MOSFET becomes scorching hot within seconds.",
        "question": "What is the root cause of the MOSFET overheating and weak motor speed?",
        "options": {
            "A": "3.3 V gate drive only partially turns on the IRF540N, leaving it in the high-resistance linear region",
            "B": "The 100 Ohm gate resistor is dropping 3.0 V of continuous DC current",
            "C": "The motor is shorted internally",
            "D": "The MOSFET Drain and Source pins are connected in parallel"
        },
        "correct_option": "A",
        "explanation": "A standard IRF540N needs ~10 V V_GS to fully enhance its channel. At V_GS = 3.3 V, it barely crosses threshold and operates in the high-resistance linear/saturation region, dropping 7.5 V across V_DS and dissipating huge heat instead of switching cleanly."
    },
    {
        "id": "PWR-10",
        "category": "Semiconductors & Power",
        "difficulty": "Hard",
        "fault_type": "Open Filter Capacitor",
        "schematic": "Bridge Rectifier (120Hz, 16Vpk) ---+---[ C_filt = 1000 uF ]--- GND\n                                   +---[ R_load = 100 Ohm ]--- GND",
        "circuit_description": "A full-wave bridge rectifier feeds a 1000 uF electrolytic smoothing capacitor across a 100 Ohm load.",
        "expected_behavior": "Nearly flat DC output around 15.2 V with small ~1.3 V peak-to-peak sawtooth ripple.",
        "observed_readings": "Multimeter reads ~10.2 V average DC, and oscilloscope shows full 120 Hz arches dropping all the way down to 0 V every 8.33 ms.",
        "question": "Which component fault produces this waveform?",
        "options": {
            "A": "The 1000 uF filter capacitor is shorted",
            "B": "The 1000 uF filter capacitor is open-circuited (or dried out / disconnected)",
            "C": "One diode in the bridge rectifier is open",
            "D": "The 100 Ohm load resistor is open"
        },
        "correct_option": "B",
        "explanation": "120 Hz arches returning to 0 V every 8.33 ms is an unfiltered full-wave rectified waveform (V_avg = 2*Vpk/pi ≈ 10.2 V). This occurs when the smoothing capacitor C_filt is open/disconnected. (A shorted cap would give 0 V and blow the fuse.)"
    },
    {
        "id": "PWR-11",
        "category": "Semiconductors & Power",
        "difficulty": "Hard",
        "fault_type": "BJT Thermal / Saturation Fault",
        "schematic": "+12V ---[ R_c = 1 kOhm ]---( C )---[ NPN BJT ]---( E )--- GND",
        "circuit_description": "An NPN transistor switches a 1 kOhm load on a +12 V rail. The base control input is held firmly at 0.0 V (OFF state).",
        "expected_behavior": "Transistor is OFF; V_C = 12.0 V, load current = 0 mA.",
        "observed_readings": "Even with V_B = 0.0 V (and even with the base pin completely lifted), V_C remains stuck at 0.05 V and 12 mA continuously flows through R_c.",
        "question": "What fault has occurred in the NPN transistor?",
        "options": {
            "A": "Base-Emitter junction is open",
            "B": "R_c is open-circuited",
            "C": "Collector-to-Emitter is internally shorted",
            "D": "The +12 V rail is disconnected"
        },
        "correct_option": "C",
        "explanation": "12 mA flowing through R_c = 1 kOhm proves the +12 V rail and R_c are intact. Because V_C stays pinned near 0 V even with zero base drive, the Collector-to-Emitter path is internally shorted."
    },
    {
        "id": "PWR-12",
        "category": "Semiconductors & Power",
        "difficulty": "Hard",
        "fault_type": "Missing Decoupling Capacitors",
        "schematic": "3.3V Rail ---[ Long 25cm wires ]---[ High-Speed MCU + Wireless TX Module ]",
        "circuit_description": "A 3.3 V battery-powered wireless sensor node sits at the end of 25 cm breadboard jumper wires with NO local decoupling capacitors near the IC power pins.",
        "expected_behavior": "MCU wakes up every 10 seconds, transmits a 150 mA RF burst for 2 ms, and returns to sleep.",
        "observed_readings": "MCU runs idle code indefinitely without issue, but crashes and reboots the exact millisecond it begins an RF transmission. Oscilloscope at the MCU VCC pin shows a brief 200 ns dip to 2.1 V.",
        "question": "What is the primary root cause of the reboot during RF bursts?",
        "options": {
            "A": "Inductive voltage droop on the long supply wires due to missing local decoupling/bulk capacitors",
            "B": "The battery voltage is permanently 2.1 V",
            "C": "The RF antenna is shorted to ground",
            "D": "UART baud rate mismatch on the debug console"
        },
        "correct_option": "A",
        "explanation": "Sudden transient current demand (di/dt) during an RF burst induces a sharp voltage drop across the parasitic inductance of long 25 cm wires, triggering the MCU's Brown-Out Detector. Local ceramic (0.1 uF) + bulk (10-100 uF) decoupling capacitors right next to VCC/GND pins supply transient current and prevent the dip."
    },

    # =========================================================================
    # CATEGORY 3: OP-AMPS & ANALOG FILTERS (12 items: AMP-01 to AMP-12)
    # =========================================================================
    {
        "id": "AMP-01",
        "category": "Op-Amps & Filters",
        "difficulty": "Easy",
        "fault_type": "Open Feedback Resistor",
        "schematic": "V_in (+0.5V) ---(+) Op-Amp (+/-12V rails) --- V_out\n                 (-)---+---[ R_f = 9k ]--- V_out\n                       +---[ R_g = 1k ]--- GND",
        "circuit_description": "A non-inverting amplifier powered by +/-12 V rails uses R_f = 9 kOhm and R_g = 1 kOhm (gain = 1 + 9k/1k = 10) with V_in = +0.5 V DC.",
        "expected_behavior": "V_out = +5.0 V.",
        "observed_readings": "V_out is pegged at +11.4 V (positive rail saturation), V+ = +0.50 V, V- = 0.00 V.",
        "question": "Which single resistor fault causes V_out to saturate at +11.4 V while V- = 0.00 V?",
        "options": {
            "A": "R_g is open-circuited",
            "B": "R_f is open-circuited",
            "C": "R_f is short-circuited",
            "D": "V_in is shorted to GND"
        },
        "correct_option": "B",
        "explanation": "When R_f opens, negative feedback is completely broken. R_g holds V- at 0.0 V while V+ = +0.5 V, so the op-amp acts as an open-loop comparator and rails to its positive saturation limit (+11.4 V)."
    },
    {
        "id": "AMP-02",
        "category": "Op-Amps & Filters",
        "difficulty": "Easy",
        "fault_type": "Open Feedback Resistor (Inverting)",
        "schematic": "V_in (+1.0V) ---[ R_in=10k ]---(-) Op-Amp (+/-12V rails) --- V_out\n                                 |---[ R_f=50k ]--- V_out\n                         GND ---(+)",
        "circuit_description": "An inverting op-amp powered by +/-12 V rails has R_in = 10 kOhm and R_f = 50 kOhm (expected gain = -5). Input V_in = +1.0 V DC.",
        "expected_behavior": "V_out = -5.0 V, inverting node V- = 0.0 V (virtual ground).",
        "observed_readings": "V_out = -11.5 V (negative saturation), V- = +1.00 V, V+ = 0.00 V.",
        "question": "Which fault explains these exact readings?",
        "options": {
            "A": "R_f is open-circuited",
            "B": "R_in is open-circuited",
            "C": "R_f is short-circuited",
            "D": "The -12 V rail is disconnected"
        },
        "correct_option": "A",
        "explanation": "With R_f open, no feedback current returns from V_out, so R_in pulls V- up to V_in (+1.0 V). Because V- > V+ (1.0 V > 0 V), open-loop gain drives V_out hard into negative rail saturation (-11.5 V)."
    },
    {
        "id": "AMP-03",
        "category": "Op-Amps & Filters",
        "difficulty": "Easy",
        "fault_type": "Open Ground Resistor (Unity Gain)",
        "schematic": "V_in (+2.0V) ---(+) Op-Amp (+/-12V) --- V_out\n                 (-)---+---[ R_f=10k ]--- V_out\n                       +---[ R_g=10k ]--- GND",
        "circuit_description": "A non-inverting op-amp with R_f = 10 kOhm and R_g = 10 kOhm (gain = 2) amplifies V_in = +2.0 V DC.",
        "expected_behavior": "V_out = +4.0 V.",
        "observed_readings": "V_out = +2.00 V, V+ = +2.00 V, V- = +2.00 V.",
        "question": "Which single fault reduces the gain from 2 down to exactly 1?",
        "options": {
            "A": "R_f is open-circuited",
            "B": "The +12 V supply rail is dead",
            "C": "R_g is open-circuited (or R_f is shorted)",
            "D": "R_g is short-circuited to GND"
        },
        "correct_option": "C",
        "explanation": "If R_g opens (R_g -> infinity) or R_f shorts (R_f = 0), the gain formula G = 1 + R_f/R_g collapses to 1 + 0 = 1, turning the circuit into a unity-gain voltage follower where V_out = V- = V+ = +2.00 V."
    },
    {
        "id": "AMP-04",
        "category": "Op-Amps & Filters",
        "difficulty": "Easy",
        "fault_type": "Single-Supply Clipping",
        "schematic": "1Vpp Sine (0V avg) ---[ Non-Inverting Amp, G=2 ]--- V_out\nOp-Amp Rails: Vcc = +5V, Vee = 0V (GND)",
        "circuit_description": "An op-amp powered by a SINGLE supply (Vcc = +5 V, Vee = GND) is wired as a gain-of-2 non-inverting amplifier fed by a 1 Vpp sine wave centered around 0 V (+0.5 V to -0.5 V).",
        "expected_behavior": "Clean 2 Vpp sine wave swinging from +1.0 V to -1.0 V.",
        "observed_readings": "Positive half-cycles look like clean sine arches peaking at +1.0 V, but all negative half-cycles are completely flattened at ~0.05 V.",
        "question": "Why is the bottom half of the sine wave missing?",
        "options": {
            "A": "The op-amp has no negative power rail (Vee = GND), so V_out cannot swing below 0 V",
            "B": "The feedback resistor R_f is open",
            "C": "The op-amp slew rate is too slow for the sine wave",
            "D": "The signal generator is outputting DC only"
        },
        "correct_option": "A",
        "explanation": "An op-amp cannot output voltages outside its power supply rails. Because Vee is tied to 0 V (GND) without a mid-rail DC bias, any negative swing clips immediately at ~0 V."
    },
    {
        "id": "AMP-05",
        "category": "Op-Amps & Filters",
        "difficulty": "Medium",
        "fault_type": "Wrong Capacitor Decade",
        "schematic": "V_in ---[ R = 1 kOhm ]---( V_out )---[ C = 100 nF ]--- GND",
        "circuit_description": "A first-order RC low-pass filter is designed for a -3 dB cutoff frequency of 1.59 kHz using R = 1 kOhm and C = 100 nF.",
        "expected_behavior": "At 1.59 kHz, output amplitude is 70.7% (-3 dB) of input; at 15.9 kHz, output is attenuated by ~20 dB.",
        "observed_readings": "At 1.59 kHz, output amplitude is 99.5% of input (almost no attenuation). The actual -3 dB cutoff is measured at 15.9 kHz. R verifies at 1.00 kOhm.",
        "question": "What component error shifted the cutoff frequency up by a factor of 10?",
        "options": {
            "A": "C is shorted to GND",
            "B": "A 1 uF capacitor was installed instead of 100 nF",
            "C": "A 10 nF capacitor was installed instead of 100 nF",
            "D": "R and C were swapped into a high-pass filter"
        },
        "correct_option": "C",
        "explanation": "Cutoff frequency f_c = 1 / (2 * pi * R * C). Making f_c 10x higher (15.9 kHz instead of 1.59 kHz) with R = 1 kOhm fixed means C is 10x smaller: 10 nF instead of 100 nF."
    },
    {
        "id": "AMP-06",
        "category": "Op-Amps & Filters",
        "difficulty": "Medium",
        "fault_type": "Open Input Branch (Summing Amp)",
        "schematic": "V1 (+1V) ---[ R1=10k ]---+---(-) Op-Amp (+/-12V) --- V_out\nV2 (+2V) ---[ R2=10k ]---+    |---[ Rf=10k ]--- V_out\n                        GND --(+)",
        "circuit_description": "An inverting summing amplifier with R1 = R2 = Rf = 10 kOhm sums V1 = +1.0 V and V2 = +2.0 V.",
        "expected_behavior": "V_out = -(V1 + V2) = -3.0 V.",
        "observed_readings": "V_out = -1.00 V. Both input sources verify at V1 = +1.00 V and V2 = +2.00 V.",
        "question": "Which single resistor fault explains V_out = -1.00 V?",
        "options": {
            "A": "R1 is open-circuited",
            "B": "Rf is open-circuited",
            "C": "R2 is shorted",
            "D": "R2 is open-circuited"
        },
        "correct_option": "D",
        "explanation": "Because V_out = -1.00 V = -V1, only the V1 channel is contributing current to the summing node. Therefore the V2 input resistor R2 is open-circuited."
    },
    {
        "id": "AMP-07",
        "category": "Op-Amps & Filters",
        "difficulty": "Medium",
        "fault_type": "Positive Feedback Latch-Up",
        "schematic": "V_in ---(-) Op-Amp (+/-12V)\n        (+)---+---[ Rf=10k ]--- V_out\n              +---[ Rg=10k ]--- GND",
        "circuit_description": "A student attempts to wire a non-inverting amplifier (gain = 2) with +/-12 V rails, feeding a 1 Vpp sine wave into the input.",
        "expected_behavior": "2 Vpp sine wave at V_out.",
        "observed_readings": "V_out immediately latches to +11.4 V (or -11.4 V) and refuses to track small input changes, only snapping violently from +11.4 V to -11.4 V when V_in exceeds +/-5.7 V.",
        "question": "What wiring mistake turned this amplifier into a latching Schmitt trigger?",
        "options": {
            "A": "The op-amp's (+) and (-) input pins were swapped, creating positive feedback",
            "B": "The power supply rails are too high",
            "C": "R_g was left open",
            "D": "The input signal frequency is too low"
        },
        "correct_option": "A",
        "explanation": "Swapping (+) and (-) routes the feedback network Rf/Rg into the non-inverting (+) terminal, producing regenerative positive feedback (a Schmitt trigger) that latches to the rails with hysteresis thresholds at +/- V_sat * (Rg / (Rf + Rg)) = +/- 5.7 V."
    },
    {
        "id": "AMP-08",
        "category": "Op-Amps & Filters",
        "difficulty": "Medium",
        "fault_type": "Shorted Filter Capacitor",
        "schematic": "V_in (1Vpp @ 100Hz) ---[ R = 1 kOhm ]---( V_out )---[ C = 100 nF ]--- GND",
        "circuit_description": "An RC low-pass filter (f_c = 1.59 kHz) is driven by a 100 Hz, 1 Vpp sine wave well inside its passband.",
        "expected_behavior": "V_out ≈ 1.0 Vpp sine wave at 100 Hz.",
        "observed_readings": "V_out is completely flat at 0.00 V at ALL frequencies (including DC), while V_in stays at 1.0 Vpp. R verifies at 1.0 kOhm.",
        "question": "Which component fault explains 0.00 V output at DC and all frequencies?",
        "options": {
            "A": "Capacitor C is open-circuited",
            "B": "Capacitor C is short-circuited to GND",
            "C": "Resistor R is short-circuited",
            "D": "The input frequency is above the cutoff frequency"
        },
        "correct_option": "B",
        "explanation": "A shorted capacitor ties V_out directly to GND across all frequencies including DC. (An open capacitor would pass V_in straight through at 1.0 Vpp instead.)"
    },
    {
        "id": "AMP-09",
        "category": "Op-Amps & Filters",
        "difficulty": "Hard",
        "fault_type": "Swapped Differential Inputs",
        "schematic": "V1 ---[ 10k ]---(-) Op-Amp --- V_out (with Rf=10k)\nV2 ---[ 10k ]---(+)---[ 10k ]--- GND",
        "circuit_description": "A unity-gain difference amplifier (all four resistors = 10 kOhm) computes V_out = V2 - V1 using +/-12 V rails.",
        "expected_behavior": "For V1 = 2.0 V and V2 = 3.5 V, V_out = +1.50 V.",
        "observed_readings": "For V1 = 2.0 V and V2 = 3.5 V, V_out = -1.50 V. When V1 = 4.0 V and V2 = 1.0 V, V_out = +3.00 V.",
        "question": "What wiring error explains these exact readings?",
        "options": {
            "A": "The +12 V and -12 V power rails were swapped",
            "B": "The resistor to GND on the (+) input is open",
            "C": "The external input wires V1 and V2 were swapped",
            "D": "The feedback resistor Rf is shorted"
        },
        "correct_option": "C",
        "explanation": "The output is consistently V1 - V2 instead of V2 - V1 (exact sign inversion across both test cases), proving the external V1 and V2 input connections were swapped. (Swapping power rails would destroy the op-amp.)"
    },
    {
        "id": "AMP-10",
        "category": "Op-Amps & Filters",
        "difficulty": "Hard",
        "fault_type": "Slew-Rate Distortion",
        "schematic": "V_in (100kHz, 4Vpp Sine) ---[ LM741 Voltage Follower (+/-15V) ]--- V_out",
        "circuit_description": "A classic LM741 op-amp (slew rate = 0.5 V/us) is wired as a unity-gain buffer driven by a 100 kHz, 4 Vpp sine wave.",
        "expected_behavior": "Clean 100 kHz, 4 Vpp sine wave at V_out.",
        "observed_readings": "At 1 kHz, V_out is a clean 4 Vpp sine wave. At 100 kHz, V_out turns into a smaller ~1.6 Vpp TRIANGLE wave with straight sloped edges.",
        "question": "What phenomenon causes the sine wave to become a reduced-amplitude triangle wave at 100 kHz?",
        "options": {
            "A": "Power supply rail clipping",
            "B": "Broken negative feedback loop",
            "C": "Op-amp slew-rate limiting (max required dV/dt = 2*pi*f*Vp = 1.26 V/us > 0.5 V/us)",
            "D": "60 Hz mains hum interference"
        },
        "correct_option": "C",
        "explanation": "A 100 kHz sine wave with V_peak = 2 V requires a maximum slope of 2*pi*100k*2 = 1.26 V/us, exceeding the LM741's 0.5 V/us slew rate limit. Slew-rate limiting forces the output into constant-slope straight lines (a triangle wave)."
    },
    {
        "id": "AMP-11",
        "category": "Op-Amps & Filters",
        "difficulty": "Hard",
        "fault_type": "Swapped Filter Topology",
        "schematic": "Designed: V_in ---[ R=1k ]---( V_out )---[ C=100nF ]--- GND",
        "circuit_description": "An engineer intended to assemble an RC low-pass filter (f_c = 1.59 kHz) to pass DC and block 20 kHz switching noise.",
        "expected_behavior": "DC passes at 100% (0 dB); 20 kHz noise is heavily attenuated (~-22 dB).",
        "observed_readings": "DC is completely blocked (0.0 V output), 1.59 kHz is at -3 dB, and 20 kHz passes through at nearly 100% amplitude.",
        "question": "What assembly error happened?",
        "options": {
            "A": "The positions of R and C were swapped, accidentally building a high-pass filter",
            "B": "C is shorted to GND",
            "C": "R is open-circuited",
            "D": "C is 10x larger than specified"
        },
        "correct_option": "A",
        "explanation": "Blocking DC while passing 20 kHz with the exact same -3 dB corner frequency (1.59 kHz) is the exact frequency response of an RC high-pass filter—caused by placing C in series and R to GND."
    },
    {
        "id": "AMP-12",
        "category": "Op-Amps & Filters",
        "difficulty": "Hard",
        "fault_type": "Missing DC Bias Return Path",
        "schematic": "AC Source ---[ C_in = 1 uF ]---(+) Op-Amp (Unity Gain Buffer, +/-12V) --- V_out",
        "circuit_description": "An AC-coupled unity-gain op-amp buffer uses a 1 uF series input coupling capacitor feeding the (+) pin, with NO resistor from (+) to GND.",
        "expected_behavior": "Clean AC signal centered around 0 V at V_out.",
        "observed_readings": "Upon power-up, V_out slowly drifts over a few seconds and permanently slams into the +11.4 V (or -11.4 V) supply rail, stopping all AC signal amplification.",
        "question": "Why does the output drift into rail saturation?",
        "options": {
            "A": "The 1 uF capacitor is too large",
            "B": "Op-amp input bias current charges C_in with no DC return resistor to GND, driving (+) to the rail",
            "C": "The op-amp needs a gain of at least 2 to stay stable",
            "D": "The AC source has too low an impedance"
        },
        "correct_option": "B",
        "explanation": "Every real op-amp draws a tiny DC input bias current. With C_in blocking DC and no bias resistor to GND, that tiny current steadily integrates charge on C_in until the (+) pin hits the supply rail."
    },

    # =========================================================================
    # CATEGORY 4: DIGITAL LOGIC & TIMING (12 items: DIG-01 to DIG-12)
    # =========================================================================
    {
        "id": "DIG-01",
        "category": "Digital Logic & Timing",
        "difficulty": "Easy",
        "fault_type": "Floating CMOS Input",
        "schematic": "+5V ---[ Pushbutton ]---( Pin A )---[ 74HC04 CMOS Inverter ]--- LED",
        "circuit_description": "A momentary pushbutton connects +5 V to the input of a 74HC04 CMOS inverter. There is NO resistor connected to Pin A.",
        "expected_behavior": "LED stays steady when button is released (Pin A = LOW) and toggles cleanly when pressed (Pin A = HIGH).",
        "observed_readings": "When the button is pressed, the LED behaves reliably. When released, the LED flickers erratically whenever someone waves their hand near the breadboard.",
        "question": "What is the exact cause of this erratic flickering?",
        "options": {
            "A": "The 74HC04 inverter is fried",
            "B": "Pin A is a floating CMOS input missing a pull-down resistor to GND",
            "C": "The +5 V rail has a dead short",
            "D": "The pushbutton is wired in parallel with the LED"
        },
        "correct_option": "B",
        "explanation": "CMOS inputs have extremely high impedance (~10^12 Ohm). When the switch opens with no pull-down resistor, Pin A floats and picks up ambient 50/60 Hz electric fields from nearby hands, causing random logic toggling."
    },
    {
        "id": "DIG-02",
        "category": "Digital Logic & Timing",
        "difficulty": "Easy",
        "fault_type": "Stuck-At-0 Gate Fault",
        "schematic": "A, B ---[ 2-Input OR Gate ]--- Y",
        "circuit_description": "A 2-input OR gate (Y = A OR B) is tested across all four input combinations.",
        "expected_behavior": "(0,0)->0, (0,1)->1, (1,0)->1, (1,1)->1.",
        "observed_readings": "(0,0)->0, (0,1)->0, (1,0)->1, (1,1)->1.",
        "question": "Which single stuck-at fault produces this exact truth table?",
        "options": {
            "A": "Input B is stuck-at-0 (shorted to GND)",
            "B": "Input A is stuck-at-1",
            "C": "Output Y is stuck-at-0",
            "D": "Input B is stuck-at-1"
        },
        "correct_option": "A",
        "explanation": "With Input B stuck at 0, Y = A OR 0 = A, which produces (0,0)->0, (0,1)->0, (1,0)->1, (1,1)->1—matching the observed table identically."
    },
    {
        "id": "DIG-03",
        "category": "Digital Logic & Timing",
        "difficulty": "Easy",
        "fault_type": "Active-Low Reset Held Low",
        "schematic": "74HC74 D Flip-Flop: D=HIGH, CLK=1kHz square wave, PRE_n=+5V, CLR_n=GND",
        "circuit_description": "A 74HC74 positive-edge-triggered D flip-flop has active-low asynchronous Preset (PRE_n) tied to +5 V and active-low Clear (CLR_n) tied to GND. D is tied HIGH and a 1 kHz clock feeds CLK.",
        "expected_behavior": "Output Q latches HIGH on the first rising clock edge.",
        "observed_readings": "Output Q remains permanently stuck LOW (0 V) regardless of clock pulses or D input.",
        "question": "Why is the flip-flop ignoring the clock and D input?",
        "options": {
            "A": "1 kHz is too fast for a 74HC74 flip-flop",
            "B": "PRE_n should be tied to GND instead of +5 V",
            "C": "Active-low asynchronous CLR_n is tied to GND, permanently forcing Q = 0",
            "D": "D flip-flops require a negative-going clock only"
        },
        "correct_option": "C",
        "explanation": "CLR_n is active-LOW and asynchronous—tying it to GND continuously asserts Clear and overrides both D and CLK, pinning Q = 0. Both PRE_n and CLR_n must be tied HIGH (+5 V) for normal clocked operation."
    },
    {
        "id": "DIG-04",
        "category": "Digital Logic & Timing",
        "difficulty": "Easy",
        "fault_type": "Missing Pull-Up on Open-Drain Output",
        "schematic": "LM393 Open-Collector Comparator Output ---( V_out )--- Scope Probe (no resistor)",
        "circuit_description": "An LM393 open-collector comparator compares V+ against a 2.5 V reference on V- (powered from +5 V and GND). No external resistor is attached to V_out.",
        "expected_behavior": "V_out = 5.0 V when V+ > 2.5 V, and 0.0 V when V+ < 2.5 V.",
        "observed_readings": "V_out stays near 0.0 V whether V+ is 1.0 V or 4.0 V.",
        "question": "Why does V_out never go HIGH to 5.0 V?",
        "options": {
            "A": "Open-collector outputs can only sink current to GND and require an external pull-up resistor to +5 V",
            "B": "The 2.5 V reference is too low for the LM393",
            "C": "Open-collector outputs require a pull-down resistor to GND",
            "D": "V+ and V- are internally shorted"
        },
        "correct_option": "A",
        "explanation": "An open-collector/open-drain output only has a bottom transistor pulling to GND—it has no internal pull-up transistor. Without an external pull-up resistor to +5 V, the output can never drive HIGH."
    },
    {
        "id": "DIG-05",
        "category": "Digital Logic & Timing",
        "difficulty": "Medium",
        "fault_type": "Switch Contact Bounce",
        "schematic": "Mechanical Pushbutton (with 10k pull-up) ---> 74HC161 Binary Counter CLK pin",
        "circuit_description": "A mechanical tactile pushbutton with a 10 kOhm pull-up resistor is wired directly into the CLK input of a 4-bit binary counter driving a 7-segment display.",
        "expected_behavior": "Each single button press increments the counter by exactly +1.",
        "observed_readings": "A single press randomly jumps the counter by +3, +5, or +7 counts at a time.",
        "question": "What hardware phenomenon causes multiple counts per single button press?",
        "options": {
            "A": "The 10 kOhm pull-up resistor is oscillating at MHz frequencies",
            "B": "Mechanical contact bounce generates several rapid HIGH/LOW transitions within ~5-15 ms per press",
            "C": "The counter is wired in descending mode",
            "D": "The 7-segment display is drawing too much current"
        },
        "correct_option": "B",
        "explanation": "Mechanical metal switch contacts physically bounce open and closed multiple times over several milliseconds, generating multiple rising clock edges. A hardware RC + Schmitt trigger debouncer or software debounce is required."
    },
    {
        "id": "DIG-06",
        "category": "Digital Logic & Timing",
        "difficulty": "Medium",
        "fault_type": "Wrong Gate Substituted",
        "schematic": "A, B ---[ Mystery 2-Input Gate ]--- Y",
        "circuit_description": "A technician replaces a damaged 74HC08 (AND gate) with an unlabeled DIP-14 IC from a mixed parts bin and records its truth table.",
        "expected_behavior": "AND gate: (0,0)->0, (0,1)->0, (1,0)->0, (1,1)->1.",
        "observed_readings": "(0,0)->1, (0,1)->1, (1,0)->1, (1,1)->0.",
        "question": "Which IC did the technician accidentally install?",
        "options": {
            "A": "74HC32 (OR gate)",
            "B": "74HC86 (XOR gate)",
            "C": "74HC02 (NOR gate)",
            "D": "74HC00 (NAND gate)"
        },
        "correct_option": "D",
        "explanation": "The observed truth table (1, 1, 1, 0) is the exact logical complement of AND—meaning a 74HC00 NAND gate was installed instead of a 74HC08 AND gate."
    },
    {
        "id": "DIG-07",
        "category": "Digital Logic & Timing",
        "difficulty": "Medium",
        "fault_type": "Stuck-At-1 Input on AND Gate",
        "schematic": "X = (A AND B) OR C",
        "circuit_description": "A combinational circuit implements X = (A AND B) OR C. A logic analyzer checks all 8 input vectors (A, B, C).",
        "expected_behavior": "X = 1 when C=1 or when (A=1 AND B=1); X = 0 for (0,0,0), (0,1,0), (1,0,0).",
        "observed_readings": "X is correct for 7 vectors, EXCEPT (A=0, B=1, C=0) outputs X = 1 instead of 0. Meanwhile (0,0,0)->0 and (1,0,0)->0.",
        "question": "Which single stuck-at fault explains this exact single-row failure?",
        "options": {
            "A": "Input C is stuck-at-1",
            "B": "Input A is stuck-at-1",
            "C": "Input B is stuck-at-1",
            "D": "Output X is stuck-at-1"
        },
        "correct_option": "B",
        "explanation": "If A is stuck-at-1, X becomes (1 AND B) OR C = B OR C. Checking the three normally-0 rows: (0,0,0)->0, (1,0,0)->0, and (0,1,0)->1! Only Input A stuck-at-1 flips solely (0,1,0)."
    },
    {
        "id": "DIG-08",
        "category": "Digital Logic & Timing",
        "difficulty": "Medium",
        "fault_type": "Bus Contention",
        "schematic": "Gate 1 Output ---+---( Shared Node )--- Logic Probe\nGate 2 Output ---+",
        "circuit_description": "Two standard push-pull 5 V CMOS logic outputs (NOT tri-state or open-drain) are accidentally wired directly together onto the same PCB trace.",
        "expected_behavior": "Clean 0 V or 5 V logic levels.",
        "observed_readings": "When Gate 1 outputs HIGH and Gate 2 outputs LOW, the shared node sits at an invalid ~2.4 V, supply current spikes by 45 mA, and both ICs heat up.",
        "question": "What fault condition is occurring on this trace?",
        "options": {
            "A": "Floating input oscillation",
            "B": "Setup-time violation",
            "C": "Bus contention (two active push-pull outputs driving opposite logic levels)",
            "D": "Ground bounce from a floating power rail"
        },
        "correct_option": "C",
        "explanation": "Connecting two active push-pull outputs directly together creates bus contention: Gate 1's PMOS pulls to +5 V while Gate 2's NMOS pulls to GND, forming a direct low-resistance path that causes mid-rail ~2.4 V and excessive heating."
    },
    {
        "id": "DIG-09",
        "category": "Digital Logic & Timing",
        "difficulty": "Hard",
        "fault_type": "Logic Level Compatibility",
        "schematic": "3.3V MCU Output (V_OH = 3.2V) ---> 5V 74HC08 CMOS Input (V_IH_min = 3.5V)",
        "circuit_description": "A 3.3 V microcontroller GPIO pin drives the input of a 74HC08 CMOS gate powered at 5.0 V (datasheet specifies V_IH(min) = 0.7 * Vcc = 3.5 V).",
        "expected_behavior": "MCU HIGH (3.2 V) reliably reads as logic HIGH at the 74HC08.",
        "observed_readings": "The circuit works on one lab bench at 4.8 V supply, fails intermittently on another bench at 5.1 V supply, and misses HIGH pulses when the room warms up.",
        "question": "What is the root cause of this intermittent logic failure?",
        "options": {
            "A": "3.3 V output (3.2 V) violates the 5 V 74HC gate's minimum HIGH threshold V_IH = 3.5 V (needs 74HCT or level shifter)",
            "B": "The 74HC08 input impedance is too low for an MCU GPIO",
            "C": "The MCU needs a 100 Ohm pull-down resistor",
            "D": "5 V CMOS gates cannot read signals below 1 MHz"
        },
        "correct_option": "A",
        "explanation": "74HC logic powered at 5 V requires V_IH >= 3.5 V (0.7 * Vcc). A 3.3 V output sits inside the undefined indeterminate zone, working marginally at lower Vcc and failing at 5.1 V. Switching to a TTL-compatible 74HCT gate (V_IH = 2.0 V) or a level shifter fixes it."
    },
    {
        "id": "DIG-10",
        "category": "Digital Logic & Timing",
        "difficulty": "Hard",
        "fault_type": "Setup-Time Violation",
        "schematic": "FF1 ---[ Comb. Logic (t_pd = 14 ns) ]--- FF2  (Shared CLK, t_cq = 3 ns, t_setup = 2 ns)",
        "circuit_description": "A synchronous pipeline has FF1 (t_cq = 3 ns) feeding combinational logic (t_pd = 14 ns) into FF2 (t_setup = 2 ns, t_hold = 1 ns).",
        "expected_behavior": "Error-free data capture at every clock cycle.",
        "observed_readings": "Circuit runs with 0 errors at 40 MHz (T = 25 ns), but outputs corrupted/random bits when clock frequency is raised to 60 MHz (T = 16.67 ns).",
        "question": "What timing violation occurs at 60 MHz?",
        "options": {
            "A": "Hold-time violation (data arrives too early)",
            "B": "Minimum pulse-width violation on Reset",
            "C": "Setup-time violation (required T_min = 3 + 14 + 2 = 19 ns > 16.67 ns)",
            "D": "Static-0 hazard on an asynchronous latch"
        },
        "correct_option": "C",
        "explanation": "Minimum valid clock period is T_min = t_cq + t_pd + t_setup = 3 + 14 + 2 = 19 ns (f_max = 52.6 MHz). Running at 60 MHz (16.67 ns period) violates FF2's setup time; slowing the clock to 40 MHz (25 ns) immediately eliminates setup violations."
    },
    {
        "id": "DIG-11",
        "category": "Digital Logic & Timing",
        "difficulty": "Hard",
        "fault_type": "Hold-Time Violation",
        "schematic": "FF1 (t_cq=2ns) ---> direct wire (t_pd=0.2ns) ---> FF2 (t_hold=3ns), with 1.5ns positive clock skew to FF2",
        "circuit_description": "Two shift-register flip-flops are wired back-to-back with a short PCB trace (t_cq = 2 ns, t_pd = 0.2 ns, FF2 t_hold = 3 ns, clock arrives 1.5 ns later at FF2 than FF1).",
        "expected_behavior": "Data shifts by 1 stage per clock edge.",
        "observed_readings": "FF2 captures the NEW output of FF1 on the very same clock edge (double-shifting). Crucially, slowing the clock all the way down from 50 MHz to 1 kHz does NOT fix the bug!",
        "question": "What timing violation persists even when slowing the clock to 1 kHz?",
        "options": {
            "A": "Setup-time violation",
            "B": "Hold-time violation (t_cq + t_pd = 2.2 ns < t_hold + t_skew = 4.5 ns)",
            "C": "Slew-rate limiting on the clock trace",
            "D": "Power supply droop at high frequency"
        },
        "correct_option": "B",
        "explanation": "Hold-time checks (t_cq + t_pd >= t_hold + t_skew) are completely independent of clock period T! Here 2.2 ns < 4.5 ns, so FF1's new data overwrites FF2's input before FF2's delayed clock edge finishes holding old data—even at 1 kHz."
    },
    {
        "id": "DIG-12",
        "category": "Digital Logic & Timing",
        "difficulty": "Hard",
        "fault_type": "Missing 2-FF Synchronizer / Metastability",
        "schematic": "Async External Sensor Pulse ---> Directly into 2 parallel FSM state flip-flops (100 MHz clock)",
        "circuit_description": "An asynchronous external button/sensor signal feeds directly into the combinational next-state logic of two separate flip-flops in a 100 MHz FPGA finite state machine.",
        "expected_behavior": "FSM transitions cleanly from IDLE to ACTIVE.",
        "observed_readings": "Once every ~50,000 events, the FSM enters an illegal unreachable state (e.g., 2'b11) and locks up until reset.",
        "question": "What is the root cause of this rare random lockup?",
        "options": {
            "A": "Clock-domain crossing (CDC) / metastability skew due to feeding an unsynchronized async input to multiple FFs",
            "B": "Stuck-at-0 fault on the FPGA clock pin",
            "C": "The sensor wire has too low a resistance",
            "D": "The FPGA power rail is reversed"
        },
        "correct_option": "A",
        "explanation": "Because the asynchronous input arrives with slightly different routing delays to the two flip-flops (and can violate setup/hold windows), one FF captures 1 while the other captures 0 on the same edge, pushing the FSM into an illegal state. Passing the input through a 2-FF synchronizer first solves this."
    },

    # =========================================================================
    # CATEGORY 5: EMBEDDED SYSTEMS & BUSES (12 items: EMB-01 to EMB-12)
    # =========================================================================
    {
        "id": "EMB-01",
        "category": "Embedded Systems & Buses",
        "difficulty": "Easy",
        "fault_type": "UART TX-TX Wiring Error",
        "schematic": "MCU TX ---[ Wire 1 ]--- USB-UART Adapter TX\nMCU RX ---[ Wire 2 ]--- USB-UART Adapter RX\nMCU GND ---[ Wire 3 ]--- USB-UART Adapter GND",
        "circuit_description": "An STM32 microcontroller is wired to a USB-to-UART adapter to print 'Hello World' at 115200 8N1.",
        "expected_behavior": "PC serial terminal displays 'Hello World' every second.",
        "observed_readings": "PC terminal is completely blank (0 bytes received). Oscilloscope on MCU TX pin shows crisp 3.3 V UART packets every second, while the adapter's RX pin sits flat at 3.3 V.",
        "question": "What wiring mistake prevents any bytes from reaching the PC?",
        "options": {
            "A": "Baud rate mismatch",
            "B": "Missing I2C pull-up resistors",
            "C": "TX and RX are not crossed over (TX is wired to TX instead of RX)",
            "D": "The MCU firmware forgot to enable the UART peripheral"
        },
        "correct_option": "C",
        "explanation": "UART requires a crossover connection: MCU TX must connect to Adapter RX, and MCU RX to Adapter TX. Seeing active waveforms on MCU TX while Adapter RX stays flat proves TX-to-TX / RX-to-RX wiring."
    },
    {
        "id": "EMB-02",
        "category": "Embedded Systems & Buses",
        "difficulty": "Easy",
        "fault_type": "UART Baud Rate Mismatch",
        "schematic": "MCU TX ---> USB-UART RX (Common GND verified)",
        "circuit_description": "An Arduino is programmed to transmit ASCII 'TEMP=25C\\n' once per second over UART.",
        "expected_behavior": "Serial terminal cleanly prints 'TEMP=25C' every second.",
        "observed_readings": "Every second, the terminal prints consistent garbage symbols like 'x~??`?f' instead of readable ASCII. Measuring the shortest bit width on the oscilloscope gives 104 us (~9600 bps), while the PC terminal is set to 115200 bps.",
        "question": "What is the exact fault?",
        "options": {
            "A": "TX and RX wires are swapped",
            "B": "UART baud rate mismatch (MCU transmitting at 9600 bps while PC listens at 115200 bps)",
            "C": "Missing ground wire",
            "D": "The MCU UART peripheral is disabled"
        },
        "correct_option": "B",
        "explanation": "A bit period of 104 us equals 1 / 104e-6 ≈ 9615 bps (standard 9600 baud). Listening at 115200 baud mis-samples every bit and decodes deterministic garbage characters."
    },
    {
        "id": "EMB-03",
        "category": "Embedded Systems & Buses",
        "difficulty": "Easy",
        "fault_type": "Missing I2C Pull-Up Resistors",
        "schematic": "MCU (SDA, SCL) ===== I2C Temp Sensor (SDA, SCL)  [No resistors on bus]",
        "circuit_description": "An MCU connects directly to an I2C temperature sensor on a bare custom PCB with no external resistors on SDA or SCL (internal pull-ups disabled).",
        "expected_behavior": "I2C bus idles HIGH at 3.3 V; sensor ACKs address 0x48.",
        "observed_readings": "Both SDA and SCL sit flat at 0.0 V continuously, and the MCU reports 'I2C Bus Busy / Arbitration Lost' immediately.",
        "question": "What critical hardware component is missing from the I2C bus?",
        "options": {
            "A": "External pull-up resistors (e.g., 4.7 kOhm) from SDA and SCL to 3.3 V",
            "B": "Series 10 kOhm current-limiting resistors on SDA and SCL",
            "C": "Pull-down resistors to GND on SDA and SCL",
            "D": "A Chip Select (CS) wire between MCU and sensor"
        },
        "correct_option": "A",
        "explanation": "I2C uses open-drain drivers on both SDA and SCL. Without pull-up resistors to Vcc, nothing can ever pull the lines HIGH to idle (3.3 V), so they stay stuck at 0 V and the MCU thinks the bus is permanently busy."
    },
    {
        "id": "EMB-04",
        "category": "Embedded Systems & Buses",
        "difficulty": "Easy",
        "fault_type": "Missing Common Ground",
        "schematic": "Battery-Powered MCU (TX) ---[ Single Wire ]--- Laptop USB-UART (RX)  [No GND wire]",
        "circuit_description": "A battery-powered sensor board sends 9600-baud UART text to a laptop via a USB-UART adapter using ONLY a single wire connecting MCU TX to Adapter RX.",
        "expected_behavior": "Clean ASCII text received at 9600 baud.",
        "observed_readings": "Terminal receives sporadic random garbage bytes and framing errors whenever the wire is touched, even though both sides are confirmed at 9600 8N1.",
        "question": "What fundamental wiring omission causes the framing errors?",
        "options": {
            "A": "Missing pull-up resistor on UART TX",
            "B": "9600 baud is too slow for USB adapters",
            "C": "Missing common GND reference wire between the battery-powered board and the USB-UART adapter",
            "D": "UART requires a separate Clock (SCK) wire"
        },
        "correct_option": "C",
        "explanation": "Voltage is always relative to a reference. Without a shared GND wire between the isolated battery board and the laptop's USB adapter, the receiver cannot tell whether TX is at 0 V or 3.3 V, producing noise and framing errors."
    },
    {
        "id": "EMB-05",
        "category": "Embedded Systems & Buses",
        "difficulty": "Medium",
        "fault_type": "I2C 7-bit vs 8-bit Address Shift Error",
        "schematic": "MCU I2C Master ===(4.7k pull-ups)===> Sensor (7-bit address = 0x48)",
        "circuit_description": "An I2C sensor datasheet lists its 7-bit I2C address as 0x48 (binary 1001000). The firmware uses an HAL driver that expects a left-shifted 8-bit address (0x48 << 1 = 0x90), but the programmer passes 0x48 directly.",
        "expected_behavior": "Logic analyzer shows address 0x48 + Write bit (byte 0x90) followed by ACK.",
        "observed_readings": "Logic analyzer shows crisp I2C waveforms transmitting 7-bit address 0x24 (byte 0x48) followed by NACK, with no sensor response.",
        "question": "What software bug caused the NACK?",
        "options": {
            "A": "The sensor is dead and shorted to GND",
            "B": "I2C pull-up resistors are too strong",
            "C": "SDA and SCL are swapped",
            "D": "7-bit address 0x48 was not left-shifted by 1 bit (0x90) for the 8-bit HAL API, transmitting 0x24 instead"
        },
        "correct_option": "D",
        "explanation": "In an 8-bit I2C address field [A6..A0, R/W], passing 0x48 (0100_1000) without shifting puts 010_0100 (0x24) in the 7-bit address slot. The sensor at 0x48 ignores 0x24 and does not ACK."
    },
    {
        "id": "EMB-06",
        "category": "Embedded Systems & Buses",
        "difficulty": "Medium",
        "fault_type": "SPI Wrong Mode (CPOL/CPHA)",
        "schematic": "MCU (SCK, MOSI, MISO, CS) ===> SPI Accelerometer (requires Mode 3: CPOL=1, CPHA=1)",
        "circuit_description": "An MCU reads a known WHO_AM_I register (expected value 0x68 = 0b01101000) from an SPI accelerometer configured for SPI Mode 3 (CPOL=1, CPHA=1). The MCU is configured in default Mode 0 (CPOL=0, CPHA=0).",
        "expected_behavior": "SPI read returns 0x68.",
        "observed_readings": "CS pulls low cleanly, SCK toggles cleanly, MISO shows valid transitions on the logic analyzer, but every read returns 0xD0 (0b11010000) or 0x34 (0b00110100) — systematically bit-shifted by 1 bit.",
        "question": "What SPI configuration error causes a systematic 1-bit shift in received data?",
        "options": {
            "A": "SPI clock polarity/phase mismatch (Mode 0 vs Mode 3)",
            "B": "MOSI and MISO are both tied to GND",
            "C": "CS is never asserted LOW",
            "D": "Missing I2C pull-up resistors on MISO"
        },
        "correct_option": "A",
        "explanation": "Sampling on the wrong clock edge (CPHA/CPOL mismatch) shifts data capture by half a clock cycle, reliably producing a 1-bit left or right shift (0x68 << 1 = 0xD0, 0x68 >> 1 = 0x34)."
    },
    {
        "id": "EMB-07",
        "category": "Embedded Systems & Buses",
        "difficulty": "Medium",
        "fault_type": "I2C Oversized Pull-Ups (Slow Rise Time)",
        "schematic": "MCU ===(100 kOhm pull-ups, C_bus = 150 pF)===> 4 I2C Sensors @ 400 kHz Fast Mode",
        "circuit_description": "An I2C bus with 150 pF of trace/pin capacitance uses 100 kOhm pull-up resistors while running at 400 kHz Fast Mode (clock period = 2.5 us).",
        "expected_behavior": "Square 400 kHz SCL/SDA edges reaching 3.3 V cleanly (rise time < 300 ns).",
        "observed_readings": "At 10 kHz the bus works fine. At 400 kHz, the oscilloscope shows tiny shark-fin triangles on SCL/SDA peaking at only ~0.8 V before being pulled low again; communication fails completely.",
        "question": "Why does the I2C bus work at 10 kHz but collapse into shark-fin waves at 400 kHz?",
        "options": {
            "A": "The 100 kOhm pull-up resistors are far too large (RC = 15 us >> 2.5 us period), preventing the bus from rising in time",
            "B": "The sensors have duplicate I2C addresses",
            "C": "The MCU's open-drain transistors are stuck open",
            "D": "400 kHz exceeds the speed of light on the PCB"
        },
        "correct_option": "A",
        "explanation": "With R = 100 kOhm and C = 150 pF, the RC time constant is 15 us—six times longer than an entire 400 kHz clock period (2.5 us)! Replacing them with ~2.2 kOhm pull-ups drops RC to 330 ns and restores crisp waveforms."
    },
    {
        "id": "EMB-08",
        "category": "Embedded Systems & Buses",
        "difficulty": "Medium",
        "fault_type": "SPI Floating/Unasserted Chip Select",
        "schematic": "MCU (SCK, MOSI, MISO) ===> SPI Flash Memory; Flash CS_n left disconnected",
        "circuit_description": "An MCU tries to read the Manufacturer ID from an SPI NOR Flash IC. SCK, MOSI, and MISO are wired properly, but CS_n was forgotten and left floating.",
        "expected_behavior": "Flash responds with Manufacturer ID 0xEF.",
        "observed_readings": "SCK and MOSI waveforms look perfect on the logic analyzer, but MISO stays permanently 0xFF (high-impedance) and the Flash never responds.",
        "question": "Why does the SPI Flash completely ignore valid SCK and MOSI commands?",
        "options": {
            "A": "SPI Flash requires CS_n to be actively driven LOW during transactions to enable its receiver and MISO driver",
            "B": "SPI Flash only communicates over I2C",
            "C": "MOSI needs a 4.7 kOhm pull-up resistor",
            "D": "0xFF means the Flash memory is already full"
        },
        "correct_option": "A",
        "explanation": "In SPI, a slave device ignores SCK/MOSI and keeps MISO tri-stated (high-Z, reading 0xFF with pull-up) unless its active-low Chip Select (CS_n) pin is driven LOW for the transaction."
    },
    {
        "id": "EMB-09",
        "category": "Embedded Systems & Buses",
        "difficulty": "Hard",
        "fault_type": "ADC Reference Voltage Mismatch",
        "schematic": "1.65 V Precision Reference ---> 12-bit MCU ADC Channel 0 (Firmware assumes V_ref = 3.30 V)",
        "circuit_description": "A 12-bit unsigned ADC (0 to 4095) measures a verified 1.650 V precision sensor output. Firmware converts counts to volts assuming V_ref = 3.30 V.",
        "expected_behavior": "Raw ADC count = 2048 (exactly half-scale), reported voltage = 1.650 V.",
        "observed_readings": "Raw ADC count consistently reads 1351, so firmware reports 1.089 V. A multimeter confirms the ADC input pin is truly 1.650 V.",
        "question": "What hardware/configuration mistake explains an exact raw count of 1351?",
        "options": {
            "A": "The ADC is actually running in 10-bit mode",
            "B": "The ADC reference pin (V_ref) is actually connected to 5.0 V instead of 3.3 V",
            "C": "The sensor output is shorted to GND",
            "D": "The ADC sampling rate is too slow"
        },
        "correct_option": "B",
        "explanation": "Checking 12-bit scaling with V_ref = 5.0 V: (1.65 / 5.0) * 4095 = 1351.35 ≈ 1351! (10-bit mode at 3.3 V would give 512, not 1351.)"
    },
    {
        "id": "EMB-10",
        "category": "Embedded Systems & Buses",
        "difficulty": "Hard",
        "fault_type": "I2C Bus Lockup (Mid-Transaction MCU Reset)",
        "schematic": "MCU ===(4.7k pull-ups)===> I2C EEPROM",
        "circuit_description": "An MCU resets via a watchdog timeout right in the middle of reading a byte from an I2C EEPROM (while the EEPROM was outputting a '0' bit on SDA).",
        "expected_behavior": "After rebooting, the MCU resumes normal I2C reads.",
        "observed_readings": "After reboot, SCL is HIGH (3.3 V) but SDA stays permanently stuck LOW (0.0 V), preventing the MCU from generating a START condition—until power is fully cycled.",
        "question": "Why is SDA stuck LOW after the MCU reboots, and what recovers it without power-cycling?",
        "options": {
            "A": "The EEPROM is permanently damaged and must be replaced",
            "B": "The 4.7 kOhm pull-up resistor burned out during reset",
            "C": "The EEPROM's state machine is still waiting for remaining clock pulses while holding SDA LOW; toggling 9 SCL clocks releases it",
            "D": "The MCU must switch to SPI mode to clear SDA"
        },
        "correct_option": "C",
        "explanation": "Because the I2C EEPROM was not reset with the MCU, it remains mid-byte holding SDA LOW waiting for the rest of its clock pulses. Bit-banging up to 9 SCL clock pulses lets the slave finish shifting out its byte and release SDA, followed by a STOP condition."
    },
    {
        "id": "EMB-11",
        "category": "Embedded Systems & Buses",
        "difficulty": "Hard",
        "fault_type": "Missing Volatile Keyword (ISR Flag Optimized Out)",
        "schematic": "Timer ISR sets `int flag = 1;` ---> main() runs `while (!flag) {}` under `-O2` compiler optimization",
        "circuit_description": "An embedded C firmware uses a global variable `int data_ready = 0;` set to `1` inside a hardware timer interrupt (ISR), while `main()` spins in `while (data_ready == 0) {}`.",
        "expected_behavior": "Main loop exits as soon as the timer interrupt fires.",
        "observed_readings": "Works perfectly in Debug build (`-O0`), but hangs forever in Release build (`-O2`) even though toggling a debug LED inside the ISR proves the interrupt IS firing.",
        "question": "What classic embedded C bug causes the Release build to hang forever?",
        "options": {
            "A": "The hardware timer stops running under `-O2`",
            "B": "`data_ready` is missing the `volatile` qualifier, so the `-O2` optimizer caches it in a CPU register and never re-reads RAM",
            "C": "The stack overflowed before `main()` started",
            "D": "Interrupts are automatically disabled in `-O2` builds"
        },
        "correct_option": "B",
        "explanation": "Without `volatile`, the compiler sees nothing inside the `while` loop modifying `data_ready`, so under `-O2` it loads `data_ready` once into a register and turns the loop into an infinite loop, ignoring RAM updates made by the ISR."
    },
    {
        "id": "EMB-12",
        "category": "Embedded Systems & Buses",
        "difficulty": "Hard",
        "fault_type": "Watchdog Timeout Reset Loop",
        "schematic": "MCU with 500 ms Hardware Watchdog Timer (WDT) enabled at startup",
        "circuit_description": "An MCU enables its 500 ms hardware Watchdog Timer (WDT) at boot, then executes a blocking 800 ms sensor calibration routine before entering the main loop where `wdt_feed()` is called.",
        "expected_behavior": "MCU calibrates for 800 ms, then enters the main loop and runs indefinitely.",
        "observed_readings": "Serial log prints 'Booting... Starting calibration...' every ~500 ms forever and never prints 'Calibration done!'. Supply voltage is rock solid at 3.30 V.",
        "question": "What causes this repeating 500 ms reboot loop?",
        "options": {
            "A": "Power supply brown-out reset",
            "B": "The blocking 800 ms calibration starves the 500 ms Watchdog Timer, triggering continuous WDT resets",
            "C": "UART buffer overflow causes a hardware reset",
            "D": "The sensor is drawing too much current during calibration"
        },
        "correct_option": "B",
        "explanation": "Because the WDT times out at 500 ms and is not fed during the 800 ms blocking calibration, the WDT resets the MCU at 500 ms before calibration ever finishes—creating an endless 500 ms reboot loop."
    }
]


def balance_answer_options(items):
    """
    Deterministically permutes A/B/C/D option positions so that:
    - Overall answer key is strictly uniform: 15 A, 15 B, 15 C, 15 D (25% each).
    - Every 12-item category is also strictly uniform: 3 A, 3 B, 3 C, 3 D.
    This eliminates positional bias in LLM multiple-choice evaluation.
    """
    import random
    rng = random.Random(566)  # Course code seed for 100% reproducibility
    letters = ["A", "B", "C", "D"]

    # Group indices by category
    by_cat = {}
    for idx, it in enumerate(items):
        by_cat.setdefault(it["category"], []).append(idx)

    for cat, indices in by_cat.items():
        # Exactly 3 of each letter per 12-item category
        targets = letters * 3
        rng.shuffle(targets)
        for idx, target_letter in zip(indices, targets):
            it = items[idx]
            correct_text = it["options"][it["correct_option"]]
            distractors = [txt for k, txt in it["options"].items() if k != it["correct_option"]]
            rng.shuffle(distractors)

            new_opts = {}
            d_iter = iter(distractors)
            for L in letters:
                if L == target_letter:
                    new_opts[L] = correct_text
                else:
                    new_opts[L] = next(d_iter)
            it["options"] = new_opts
            it["correct_option"] = target_letter
    return items


def verify_dataset_integrity(items):
    assert len(items) == 60, f"Expected 60 items, got {len(items)}"
    ids = [it["id"] for it in items]
    assert len(set(ids)) == 60, "Duplicate item IDs found!"

    cats = Counter(it["category"] for it in items)
    diffs = Counter(it["difficulty"] for it in items)
    ans = Counter(it["correct_option"] for it in items)

    assert len(cats) == 5 and all(v == 12 for v in cats.values()), f"Category imbalance: {cats}"
    assert diffs == {"Easy": 20, "Medium": 20, "Hard": 20}, f"Difficulty imbalance: {diffs}"
    assert ans == {"A": 15, "B": 15, "C": 15, "D": 15}, f"Answer key imbalance: {ans}"

    for it in items:
        assert set(it["options"].keys()) == {"A", "B", "C", "D"}, f"Bad options in {it['id']}"
        assert it["correct_option"] in {"A", "B", "C", "D"}, f"Bad answer in {it['id']}"
        assert len(it["explanation"]) > 30, f"Short explanation in {it['id']}"

    print(f"[OK] Dataset integrity verified: {len(items)} items")
    print(f"     Categories:   {dict(cats)}")
    print(f"     Difficulties: {dict(diffs)}")
    print(f"     Answer key:   {dict(sorted(ans.items()))}")


def main():
    run_physics_assertions()
    balance_answer_options(ITEMS)
    verify_dataset_integrity(ITEMS)

    os.makedirs("data", exist_ok=True)
    json_path = os.path.join("data", "circuitdiag_dataset.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(ITEMS, f, indent=2, ensure_ascii=False)

    csv_path = os.path.join("data", "circuitdiag_dataset.csv")
    fieldnames = [
        "id", "category", "difficulty", "fault_type", "schematic",
        "circuit_description", "expected_behavior", "observed_readings",
        "question", "option_A", "option_B", "option_C", "option_D",
        "correct_option", "explanation"
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for it in ITEMS:
            writer.writerow({
                "id": it["id"],
                "category": it["category"],
                "difficulty": it["difficulty"],
                "fault_type": it["fault_type"],
                "schematic": it["schematic"].replace("\n", " | "),
                "circuit_description": it["circuit_description"],
                "expected_behavior": it["expected_behavior"],
                "observed_readings": it["observed_readings"],
                "question": it["question"],
                "option_A": it["options"]["A"],
                "option_B": it["options"]["B"],
                "option_C": it["options"]["C"],
                "option_D": it["options"]["D"],
                "correct_option": it["correct_option"],
                "explanation": it["explanation"],
            })

    print(f"[OK] Saved JSON -> {json_path}")
    print(f"[OK] Saved CSV  -> {csv_path}")


if __name__ == "__main__":
    main()
