
#conditional statements
score = int(input("Enter your score: "))
if score >= 90 and score <= 100:
    print("Grade: A")
elif score >= 80 and score < 90:
    print("Grade: B")
elif score >= 70 and score < 80:
    print("Grade: C")
elif score >= 60 and score < 70:
    print("Grade: D")
elif score >= 0 and score < 60:
    print("Grade: F")
else:
    print("Invalid score. Please enter a score between 0 and 100.")


#ternary operator
file_size = int(input("Enter your file_size: "))
status = "Large file" if file_size > 1024 else "Small file"
print(status)




#nested if statements
age = int(input("Enter your age: "))

if age >= 18:
    print("You are eligible to vote.")
    if age >= 65:
        print("You are a senior citizen.")
    else:
        print("You are an adult.")
else:
    print("You are not eligible to vote.")