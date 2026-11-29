const TOKEN_KEY = 'medibot_access_token';

function showMessage(message) {
  document.getElementById('message').textContent = message;
}

function clearSession() {
  sessionStorage.removeItem(TOKEN_KEY);
}

function logout() {
  clearSession();
  fetch('/api/auth/logout', { method: 'POST' })
    .finally(() => window.location.assign('/login'));
}

async function submitCredentials(event) {
  event.preventDefault();
  const form = event.currentTarget;
  const page = document.body.dataset.page;
  const name = page === 'signup' ? document.getElementById('name').value.trim() : undefined;
  const phone = page === 'signup' ? document.getElementById('phone').value.trim() : undefined;
  const email = document.getElementById('email').value.trim();
  const password = document.getElementById('password').value;
  const button = form.querySelector('button[type="submit"]');

  if (page === 'signup' &&
      password !== document.getElementById('confirm-password').value) {
    showMessage('Passwords do not match.');
    return;
  }

  button.disabled = true;
  showMessage('');
  try {
    const response = await fetch(`/api/auth/${page === 'signup' ? 'signup' : 'login'}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name, phone, email, password }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Authentication failed.');
    if (page === 'admin-login' && data.user.role !== 'admin') {
      throw new Error('These credentials do not belong to an administrator.');
    }

    sessionStorage.setItem(TOKEN_KEY, data.access_token);
    window.location.assign(data.user.role === 'admin' ? '/admin' : '/');
  } catch (error) {
    showMessage(error.message || 'Could not reach the server.');
  } finally {
    button.disabled = false;
  }
}

async function loadAdminPage() {
  const token = sessionStorage.getItem(TOKEN_KEY);
  if (!token) {
    window.location.replace('/admin/login');
    return;
  }

  try {
    const headers = { Authorization: `Bearer ${token}` };
    const identityResponse = await fetch('/api/auth/me', { headers });
    const identityData = await identityResponse.json();
    if (!identityResponse.ok || identityData.user.role !== 'admin') {
      clearSession();
      window.location.replace('/admin/login');
      return;
    }
    document.getElementById('admin-email').textContent = identityData.user.email;

    const response = await fetch('/api/admin/queries', { headers });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Could not load patient queries.');
    document.getElementById('user-count').textContent = `${data.total} patient queries`;

    const body = document.getElementById('queries');
    body.replaceChildren();
    data.queries.forEach(query => {
      const row = document.createElement('tr');
      [
        new Date(query.created_at).toLocaleString(),
        query.name,
        query.phone,
        query.email,
        query.query,
        query.doctor_response,
        `${query.severity} (${query.confidence} confidence)`,
        query.recommended_action,
        query.emergency_contact || '—',
      ].forEach(value => {
        const cell = document.createElement('td');
        cell.textContent = value || '—';
        row.appendChild(cell);
      });
      body.appendChild(row);
    });
  } catch (error) {
    showMessage(error.message || 'Could not reach the server.');
  }
}

document.addEventListener('DOMContentLoaded', () => {
  const page = document.body.dataset.page;
  if (page === 'admin') {
    loadAdminPage();
    return;
  }

  const form = document.getElementById('auth-form');
  form.addEventListener('submit', submitCredentials);
});
