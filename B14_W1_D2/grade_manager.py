import re

students = []

DUMMY_NAMES = {
    "abc", "abcd", "abcde", "xyz", "test", "testing", "asdf", "qwerty",
    "name", "student", "sample", "dummy", "none", "null", "na", "n/a"
}


def get_grade(mark):
    if mark >= 90:
        return "A"
    elif mark >= 80:
        return "B"
    elif mark >= 70:
        return "C"
    elif mark >= 60:
        return "D"
    else:
        return "E"


def is_valid_name(name):
    # Allow only letters, spaces, and dots (for initials like "Priya S.")
    if not re.fullmatch(r"[A-Za-z.\s]+", name):
        print("Invalid name. Use only letters, spaces, or '.' for initials.")
        return False

    letters_only = re.sub(r"[^A-Za-z]", "", name).lower()

    # Reject too-short names, dummy words, or repeated characters (e.g., "aaa")
    if len(letters_only) < 2 or letters_only in DUMMY_NAMES or len(set(letters_only)) == 1:
        print(f"'{name}' is not a valid student name. Please enter a real name.")
        return False

    return True


def name_exists(name):
    normalized = " ".join(name.lower().split())
    return any(" ".join(s["name"].lower().split()) == normalized for s in students)

def has_initial(name):
    parts = [p.strip(".") for p in name.split()]
    return len(parts) >= 2 and any(len(p) == 1 for p in parts)


def get_unique_student_name():
    duplicate_stage = 0
    base_name = ""

    while True:
        if duplicate_stage == 0:
            name = input("Enter student name: ").strip()
        elif duplicate_stage == 1:
            name = input(
                f"Enter student name with initial (e.g., '{base_name} S'): "
            ).strip()
        else:
            name = input(
                f"Enter student name with father's name (e.g., '{base_name} Ramesh'): "
            ).strip()

        if not is_valid_name(name):
            continue

        cleaned_name = " ".join(name.split())

        if not name_exists(cleaned_name):
            return cleaned_name

        if duplicate_stage == 0 and not has_initial(cleaned_name):
            base_name = cleaned_name
            print(
                f"A student with the name '{cleaned_name}' is already present. "
                f"Please add the student's initial (e.g., '{cleaned_name} S')."
            )
            duplicate_stage = 1
        elif duplicate_stage < 2:
            base_name = cleaned_name
            print(
                f"A student with the name '{cleaned_name}' is already present. "
                f"Please add the father's name (e.g., '{cleaned_name} Ramesh')."
            )
            duplicate_stage = 2
        else:
            print(
                f"'{cleaned_name}' is already present. Please enter a distinct full name "
                f"(e.g., '{cleaned_name} Kumar')."
            )

def add_student():
    name = get_unique_student_name()

    while True:
        raw_mark = input(f"Enter mark for {name} (0-100): ").strip()
        try:
            mark = float(raw_mark)
            if 0 <= mark <= 100:
                mark = int(mark) if mark.is_integer() else mark
                break
            else:
                print("Mark must be between 0 and 100.")
        except ValueError:
            print("Invalid input. Please enter a numeric value.")

    grade = get_grade(mark)
    students.append({
        "name": name,
        "mark": mark,
        "grade": grade,
    })
    print(f"Added {name} ({mark} - Grade {grade}).")


def show_results():
    if not students:
        print("\nNo students added yet.")
        return

    name_width = max(15, max(len(s["name"]) for s in students) + 2)
    print(f"\n{'Name':<{name_width}} {'Mark':<8} {'Grade':<6}")
    print("-" * (name_width + 16))
    for s in students:
        print(f"{s['name']:<{name_width}} {s['mark']:<8} {s['grade']:<6}")

    marks = [s["mark"] for s in students]
    avg = sum(marks) / len(marks)
    print(f"\nAverage: {avg:.1f}")
    print(f"Highest: {max(marks)}  Lowest: {min(marks)}")


def main():
    while True:
        print("\n--- Student Grade Manager ---")
        print("1. Add student")
        print("2. Show results")
        print("3. Quit")

        choice = input("Choose an option (1/2/3): ").strip()

        if choice == "1":
            add_student()
        elif choice == "2":
            show_results()
        elif choice == "3":
            print("Goodbye!")
            break
        else:
            print("Invalid choice. Please enter 1, 2, or 3.")


if __name__ == "__main__":
    main()