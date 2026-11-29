Drop PDF or TXT medical reference documents here.
MediBot indexes these documents in a persistent ChromaDB collection alongside
live PubMed / OpenFDA / RxNorm APIs. The default database directory is
chroma_data/; set CHROMA_DB_PATH to change it. ChromaDB may download its default
embedding model the first time documents are indexed. On Linux, the app uses
pysqlite3-binary automatically when the system SQLite is older than 3.35.

Performance services
--------------------
Set REDIS_URL to a reachable Redis instance (default:
redis://localhost:6379/0). Redis caches public PubMed, drug-label, and condition
lookup results for 15–60 minutes. Generated patient-specific responses are not
cached. If Redis is unavailable, the application logs a warning and continues
without the cache.

Authentication setup
--------------------
Set these variables in the local, git-ignored .env file before starting the server:

JWT_SECRET_KEY: a private random value of at least 32 characters. Generate one
with: python -c "import secrets; print(secrets.token_urlsafe(48))"
ADMIN_EMAIL: the email address for the administrator sign-in.
ADMIN_PASSWORD: the administrator password (at least 12 bytes).

For example, add ADMIN_EMAIL=admin@example.com and ADMIN_PASSWORD=<your private
password> to .env. Do not send the password in chat or commit it.

The admin email and password are read from .env. Patient accounts are stored in
users.sqlite3 with password hashes, not plaintext passwords. The admin
dashboard shows the submitted patient queries and their associated details.

Emergency calling
-----------------
When an analysis is rated moderate or critical, MediBot attempts a Twilio call
and SMS only to the emergency contact number explicitly entered by the user.
Keep the contact number current and ensure Twilio is configured. This
model-generated severity estimate is not a medical diagnosis or a substitute
for contacting local emergency services when needed.

AI triage limitations
---------------------
MediBot provides educational information and urgency guidance, not a medical
diagnosis. Image observations are limited to visible features; an image cannot
establish vital signs or rule out internal disease. The severity confidence is
an unvalidated model estimate. Seek a qualified clinician for diagnosis and
treatment, and contact local emergency services for possible emergencies.
