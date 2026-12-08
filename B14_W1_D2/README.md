# Week 1 – Day 2: Student Grade Manager | Social Eagle AI Course

## Overview
A terminal-based Python program (`grade_manager.py`) that records student marks, calculates grades using an inclusive grading scale, and displays a dynamically aligned summary table with class statistics.

## Features
- **Smart Duplicate-Name Handling:**
  - If a duplicate student name is entered (e.g., `Priya`), the program prompts the user to add the student's initial (e.g., `Priya S`).
  - If the entered duplicate already includes an initial (e.g., `Priya S`), the program automatically detects it and skips straight to asking for the father's name (e.g., `Priya S Ramesh`).
- **Strict Name Validation:** Blocks empty inputs, numbers, special symbols, repeated characters (e.g., `aaa`), and dummy placeholder names (e.g., `abc`, `xyz`, `test`) while allowing letters, spaces, and periods for initials.
- **Inclusive Grading Scale:**
  - **A:** 90 – 100
  - **B:** 80 – 89
  - **C:** 70 – 79
  - **D:** 60 – 69
  - **E:** Below 60
- **Robust Input Validation:** Handles non-numeric marks (`abc`), out-of-range marks (`105`, `-5`), invalid menu choices, and viewing results before adding any students—without crashing.
- **Dynamic Summary Table:** Automatically adjusts column widths for longer names and displays the class average, highest mark, and lowest mark.

## How to Run
```bash
python grade_manager.py
```

## Sample Output Screenshot
![Student Grade Manager Output](path/to/output-screenshot.png)