Drop PDF or TXT medical reference documents here.
MediBot indexes them alongside live PubMed / OpenFDA / RxNorm APIs.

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
users.sqlite3 with password hashes, not plaintext passwords. The admin user list
shows account email, role, and creation time; it does not expose passwords or
medical queries.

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
