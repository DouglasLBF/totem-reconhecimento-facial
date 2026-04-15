import sys, os, re
sys.path.insert(0, 'src')
from dotenv import load_dotenv
load_dotenv('.env')
import psycopg2

url = os.getenv('DATABASE_URL', '')
m = re.match(r'.*://([^:]+):([^@]+)@([^:/]+):?(\d+)?/(.+)', url)
user, pwd, host, port, db = m.groups()
port = port or '5432'

conn = psycopg2.connect(dbname='postgres', user=user, password=pwd, host=host, port=port)
conn.autocommit = True
cur = conn.cursor()
cur.execute("SELECT 1 FROM pg_database WHERE datname=%s", (db,))
if not cur.fetchone():
    cur.execute(f'CREATE DATABASE {db}')
    print(f'Banco {db} criado.')
else:
    print(f'Banco {db} ja existe.')
conn.close()
