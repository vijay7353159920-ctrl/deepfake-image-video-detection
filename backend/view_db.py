import sqlite3
import pandas as pd

# Connect to your database
conn = sqlite3.connect('database.db')

print("--- REGISTERED USERS ---")
# We use pandas to print it in a nice, clean table format
users_query = pd.read_sql_query("SELECT id, username, email FROM users", conn)
print(users_query)

print("\n--- RECENT AI SCANS ---")
scans_query = pd.read_sql_query("SELECT id, username, is_fake, confidence, timestamp FROM scans LIMIT 5", conn)
print(scans_query)

conn.close()