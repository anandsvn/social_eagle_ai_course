# Week 1 – Day 2: Student Grade Manager | Social Eagle AI Course

## Overview
A terminal-based Python program (`grade_manager.py`) that records student marks, calculates grades using an inclusive grading scale, and displays an aligned summary table with class statistics.

## Features
- **Duplicate-Safe Storage:** Uses a list of dictionaries so multiple students with the same name (e.g., two students named "Priya") are stored without overwriting each other.
- **Inclusive Grading Scale:** A (90–100), B (80–89), C (70–79), D (60–69), E (Below 60).
- **Input Validation:** Handles non-numeric input (`abc`), out-of-range marks (`105`, `-5`), empty entries, and viewing results before any students are added—without crashing.
- **Summary Output:** Prints an aligned table along with the class average, highest mark, and lowest mark.

## How to Run
```bash
python grade_manager.py