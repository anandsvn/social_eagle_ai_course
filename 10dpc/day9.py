
import requests

output = requests.get("https://www.google.com")

print(output.status_code)