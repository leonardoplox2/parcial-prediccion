import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'airweb')))
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'airweb.settings')
import django
django.setup()
from django.test import Client

client = Client(HTTP_HOST='localhost')
response = client.get('/dengue/')
print(response.status_code)
print(response.content[:400].decode('utf-8', errors='replace'))
