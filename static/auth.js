const TOKEN_KEY = 'medibot_access_token';

function showMessage(message) {
  document.getElementById('message').textContent = message;
}

function clearSession() {
  sessionStorage.removeItem(TOKEN_KEY);
}

function logout() {
  clearSession();
  window.location.assign('/admin/login');
}

async function submitCredentials(event) {
  event.preventDefault();
  const form = event.currentTarget;
  const page = document.body.dataset.page;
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
      body: JSON.stringify({ email, password }),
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

    const response = await fetch('/api/admin/users', { headers });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Could not load user accounts.');
    document.getElementById('user-count').textContent = `${data.total} accounts`;

    const body = document.getElementById('users');
    body.replaceChildren();
    data.users.forEach(user => {
      const row = document.createElement('tr');
      [user.email, user.role, new Date(user.created_at).toLocaleString()].forEach(value => {
        const cell = document.createElement('td');
        cell.textContent = value;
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
  if (new URLSearchParams(window.location.search).has('reason')) {
    showMessage('Please sign in with an administrator account.');
  }
});
