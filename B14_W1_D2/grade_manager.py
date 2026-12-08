students = []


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


def add_student():
    while True:
        name = input("Enter student name: ").strip()
        if name:
            break
        print("Name cannot be empty. Please try again.")

    while True:
        raw_mark = input(f"Enter mark for {name} (0-100): ").strip()
        try:
            mark = float(raw_mark)
            if 0 <= mark <= 100:
                # Store as int if it's a whole number (e.g., 92 instead of 92.0)
                mark = int(mark) if mark.is_integer() else mark
                break
            else:
                print("Mark must be between 0 and 100.")
        except ValueError:
            print("Invalid input. Please enter a numeric value.")

    students.append({
        "name": name,
        "mark": mark,
        "grade": get_grade(mark),
    })
    print(f"Added {name} ({mark} - Grade {get_grade(mark)}).")


def show_results():
    if not students:
        print("\nNo students added yet.")
        return

    print(f"\n{'Name':<15} {'Mark':<8} {'Grade':<6}")
    print("-" * 30)
    for s in students:
        print(f"{s['name']:<15} {s['mark']:<8} {s['grade']:<6}")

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
    