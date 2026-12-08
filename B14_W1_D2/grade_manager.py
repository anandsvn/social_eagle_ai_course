from itertools import count
import re

students = []
roll_no_counter = count(1)

DUMMY_NAMES = {
    "abc", "abcd", "abcde", "xyz", "test", "testing", "asdf", "qwerty",
    "name", "student", "sample", "dummy", "none", "null", "na"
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
        print(f"'{name}' is not a valid name. Please enter a real name.")
        return False

    return True


def normalize_name(name):
    return " ".join(name.replace(".", " ").lower().split())


def name_exists(name):
    normalized = normalize_name(name)
    return any(normalize_name(s["name"]) == normalized for s in students)


def get_student_name():
    while True:
        name = input("Enter student name: ").strip()
        if is_valid_name(name):
            cleaned_name = " ".join(name.split())
            break

    if name_exists(cleaned_name):
        print(f"A student named '{cleaned_name}' already exists.")
        while True:
            father_name = input(f"Enter father's name for {cleaned_name}: ").strip()
            if is_valid_name(father_name):
                cleaned_father_name = " ".join(father_name.split())
                full_name = f"{cleaned_name} {cleaned_father_name}"
                if name_exists(full_name):
                    print(f"Note: '{full_name}' already exists, but a unique Roll No will distinguish them.")
                return full_name

    return cleaned_name


def add_student():
    name = get_student_name()
    roll_no = next(roll_no_counter)
    print(f"Assigned Roll No: {roll_no}")

    while True:
        raw_mark = input(f"Enter mark for {name} (Roll No: {roll_no}) (0-100): ").strip()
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
        "roll_no": roll_no,
        "name": name,
        "mark": mark,
        "grade": grade,
    })
    print(f"Added {name} (Roll No: {roll_no}, Mark: {mark} - Grade {grade}).")


def show_results():
    if not students:
        print("\nNo students added yet.")
        return

    roll_width = max(10, max(len(str(s["roll_no"])) for s in students) + 2)
    name_width = max(15, max(len(s["name"]) for s in students) + 2)

    print(f"\n{'Roll No':<{roll_width}} {'Name':<{name_width}} {'Mark':<8} {'Grade':<6}")
    print("-" * (roll_width + name_width + 17))
    for s in students:
        print(f"{s['roll_no']:<{roll_width}} {s['name']:<{name_width}} {s['mark']:<8} {s['grade']:<6}")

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
