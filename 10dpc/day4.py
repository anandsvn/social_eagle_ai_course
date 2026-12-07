
#for loop

a = {"name": "John", "age": 30, "city": "New York"}
for key, value in a.items():
    print(key, ":", value)


keys = ["name", "age", "city"]
values = ["Anand", 32, "Chennai"]


result = {}

for key, value in zip(keys, values):
    result[key] = value

print(result)
print(type(result))