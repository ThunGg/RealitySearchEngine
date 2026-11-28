export class AdminController {
  constructor() {
    this.adminMessage = this.adminMessage.bind(this);
    this.adminRequest = this.adminRequest.bind(this);
    this.setAdminUser = this.setAdminUser.bind(this);
    this.clearSensitiveAdminFields = this.clearSensitiveAdminFields.bind(this);
    this.showNewPassword = this.showNewPassword.bind(this);
    this.refreshAdmins = this.refreshAdmins.bind(this);
    this.fillSourceForm = this.fillSourceForm.bind(this);
    this.sourceTypeChanged = this.sourceTypeChanged.bind(this);
    this.sourceModeChanged = this.sourceModeChanged.bind(this);
    this.refreshSources = this.refreshSources.bind(this);
    this.updateCaptureStatus = this.updateCaptureStatus.bind(this);
    this.adminModal = document.getElementById('admin-modal');
    this.adminStatus = document.getElementById('admin-status');
    this.loginView = document.getElementById('admin-login-view');
    this.workspace = document.getElementById('admin-workspace');
    this.sourceForm = document.getElementById('source-form');
    this.sourceMode = document.getElementById('source-mode');
    this.sourceChoose = document.getElementById('source-choose');
    this.sourceId = document.getElementById('source-id');
    this.sourceType = document.getElementById('source-type');
    this.youtubeUrl = document.getElementById('youtube-url');
    this.adminRows = document.getElementById('level2-admin-rows');
    this.resetAdminForm = document.getElementById('reset-admin-form');
    this.ownPasswordForm = document.getElementById('own-password-form');
    this.csrfToken = null;
    this.adminSources = [];
    document.getElementById('check-capture').addEventListener('click', async () => {
      try {
        await this.refreshSources(this.sourceMode.value === 'edit' ? this.sourceChoose.value : '');
      } catch (error) {
        this.adminMessage(error.message, true);
      }
    });
    this.sourceId.addEventListener('input', this.updateCaptureStatus);
    document.getElementById('admin-open').addEventListener('click', async () => {
      this.adminModal.hidden = false;
      this.adminMessage('');
      try {
        const user = await this.adminRequest('/api/admin/me');
        this.setAdminUser(user);
        this.adminMessage('Logged in');
        await this.refreshSources();
        if (user.role === 1) await this.refreshAdmins();
      } catch (error) {
        this.setAdminUser(null);
        if (!error.message.includes('Admin login required')) this.adminMessage(error.message, true);
      }
    });
    document.getElementById('admin-close').addEventListener('click', async event => {
      const closeButton = event.currentTarget;
      if (this.csrfToken) {
        closeButton.disabled = true;
        try {
          await this.adminRequest('/api/admin/logout', {});
        } catch (error) {
          // An expired/revoked session is already logged out on the server.
          if (error.status !== 401) {
            this.adminMessage(error.message, true);
            return;
          }
        } finally {
          closeButton.disabled = false;
        }
      }
      this.setAdminUser(null);
      document.getElementById('admin-login-form').reset();
      this.adminModal.hidden = true;
      this.adminMessage('');
    });
    this.sourceMode.addEventListener('change', this.sourceModeChanged);
    this.sourceType.addEventListener('change', this.sourceTypeChanged);
    this.sourceChoose.addEventListener('change', () => {
      this.fillSourceForm();
      this.updateCaptureStatus();
    });
    document.getElementById('admin-login-form').addEventListener('submit', async event => {
      event.preventDefault();
      const loginForm = event.currentTarget;
      const data = Object.fromEntries(new FormData(loginForm));
      try {
        const user = await this.adminRequest('/api/admin/login', data, false);
        this.setAdminUser(user);
        loginForm.reset();
        this.adminMessage('Logged in');
        await this.refreshSources();
        if (user.role === 1) await this.refreshAdmins();
      } catch (error) {
        this.adminMessage(error.message, true);
      }
    });
    this.sourceForm.addEventListener('submit', async event => {
      event.preventDefault();
      const data = Object.fromEntries(new FormData(this.sourceForm));
      try {
        const saved = await this.adminRequest('/api/admin/sources', data);
        this.adminMessage(`Saved ${saved.source_id}.`);
        await this.refreshSources(saved.source_id);
        if (data.mode === 'add') {
          this.sourceMode.value = 'edit';
          this.sourceModeChanged();
        }
      } catch (error) {
        this.adminMessage(error.message, true);
      }
    });
    document.getElementById('create-admin-form').addEventListener('submit', async event => {
      event.preventDefault();
      const createAdminForm = event.currentTarget;
      const data = Object.fromEntries(new FormData(createAdminForm));
      try {
        const user = await this.adminRequest('/api/admin/users', data);
        this.adminMessage(`Created level 2 admin ${user.username}.`);
        createAdminForm.reset();
        this.showNewPassword(user.username, data.password);
        await this.refreshAdmins();
      } catch (error) {
        this.adminMessage(error.message, true);
      }
    });
    this.resetAdminForm.addEventListener('submit', async event => {
      event.preventDefault();
      const data = Object.fromEntries(new FormData(this.resetAdminForm));
      try {
        await this.adminRequest('/api/admin/users/reset', data);
        this.resetAdminForm.reset();
        this.resetAdminForm.hidden = true;
        this.showNewPassword(data.username, data.new_password);
        this.adminMessage(`Changed password for ${data.username}; existing sessions ended.`);
      } catch (error) {
        this.adminMessage(error.message, true);
      }
    });
    this.ownPasswordForm.addEventListener('submit', async event => {
      event.preventDefault();
      const data = Object.fromEntries(new FormData(this.ownPasswordForm));
      if (data.new_password !== data.confirm_password) {
        this.adminMessage('New passwords do not match.', true);
        return;
      }
      try {
        await this.adminRequest('/api/admin/password', {
          current_password: data.current_password,
          new_password: data.new_password
        });
        this.setAdminUser(null);
        this.adminMessage('Password changed. Log in again.');
      } catch (error) {
        this.adminMessage(error.message, true);
      }
    });
    document.getElementById('cancel-admin-reset').addEventListener('click', () => {
      this.resetAdminForm.reset();
      this.resetAdminForm.hidden = true;
    });
    document.getElementById('hide-one-time-password').addEventListener('click', () => {
      document.getElementById('one-time-password-value').textContent = '';
      document.getElementById('one-time-password').hidden = true;
    });
    document.querySelectorAll('[data-toggle-password]').forEach(button => {
      button.addEventListener('click', () => {
        const input = document.getElementById(button.dataset.togglePassword);
        input.type = input.type === 'password' ? 'text' : 'password';
      });
    });
  }
  adminMessage(message, error = false) {
    this.adminStatus.textContent = message;
    this.adminStatus.classList.toggle('error', error);
  }
  async adminRequest(path, payload, useCsrf = true) {
    const response = await fetch(path, {
      method: payload === undefined ? 'GET' : 'POST',
      headers: {
        ...(payload === undefined ? {} : {
          'Content-Type': 'application/json'
        }),
        ...(useCsrf && this.csrfToken ? {
          'X-CSRF-Token': this.csrfToken
        } : {})
      },
      credentials: 'same-origin',
      ...(payload === undefined ? {} : {
        body: JSON.stringify(payload)
      })
    });
    // Clear stale authentication even if an error response has no JSON body.
    if (response.status === 401 && path !== '/api/admin/login') {
      this.setAdminUser(null);
    }
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      const error = new Error(data.error || `HTTP ${response.status}`);
      error.status = response.status;
      throw error;
    }
    return data;
  }
  setAdminUser(user) {
    this.csrfToken = user?.csrf_token || null;
    this.loginView.hidden = !!user;
    this.workspace.hidden = !user;
    document.getElementById('create-admin-view').hidden = !user || user.role !== 1;
    const identity = document.getElementById('admin-identity');
    identity.textContent = user ? `${user.username} · Level ${user.role} admin` : '';
    identity.hidden = !user;
    document.getElementById('admin-close').textContent = user ? 'Close & Log out' : 'Close';
    if (!user) {
      this.adminSources = [];
      this.sourceChoose.replaceChildren();
      this.clearSensitiveAdminFields();
    }
  }
  clearSensitiveAdminFields() {
    document.getElementById('create-admin-form').reset();
    this.ownPasswordForm.reset();
    this.resetAdminForm.reset();
    this.resetAdminForm.hidden = true;
    document.getElementById('one-time-password-value').textContent = '';
    document.getElementById('one-time-password').hidden = true;
    for (const input of [document.getElementById('create-admin-password'), document.getElementById('reset-admin-password')]) input.type = 'password';
    this.adminRows.replaceChildren();
  }
  showNewPassword(username, password) {
    document.getElementById('one-time-password-label').textContent = `New password for ${username}. Copy it now; it cannot be retrieved later.`;
    document.getElementById('one-time-password-value').textContent = password;
    document.getElementById('one-time-password').hidden = false;
  }
  async refreshAdmins() {
    const data = await this.adminRequest('/api/admin/users');
    this.adminRows.replaceChildren();
    for (const user of data.users) {
      const row = document.createElement('tr');
      const name = document.createElement('td');
      name.textContent = user.username;
      const actions = document.createElement('td');
      const reset = document.createElement('button');
      reset.type = 'button';
      reset.textContent = 'Reset password';
      reset.addEventListener('click', () => {
        this.resetAdminForm.reset();
        this.resetAdminForm.hidden = false;
        document.getElementById('reset-admin-username').value = user.username;
        document.getElementById('reset-admin-heading').textContent = `Set new password for ${user.username}`;
        document.getElementById('one-time-password-value').textContent = '';
        document.getElementById('one-time-password').hidden = true;
      });
      const remove = document.createElement('button');
      remove.type = 'button';
      remove.className = 'danger';
      remove.textContent = 'Delete';
      remove.addEventListener('click', async () => {
        if (!confirm(`Delete level 2 admin ${user.username}? Their sessions will end.`)) return;
        try {
          await this.adminRequest('/api/admin/users/delete', {
            username: user.username
          });
          this.resetAdminForm.hidden = true;
          document.getElementById('one-time-password-value').textContent = '';
          document.getElementById('one-time-password').hidden = true;
          await this.refreshAdmins();
          this.adminMessage(`Deleted ${user.username}.`);
        } catch (error) {
          this.adminMessage(error.message, true);
        }
      });
      actions.append(reset, remove);
      row.append(name, actions);
      this.adminRows.append(row);
    }
  }
  fillSourceForm() {
    const source = this.adminSources.find(row => row.source_id === this.sourceChoose.value);
    if (!source) return;
    this.sourceId.value = source.source_id;
    this.sourceType.value = source.source_type;
    this.youtubeUrl.value = source.youtube_url ?? '';
    this.sourceTypeChanged();
    for (const field of ['location_name', 'postal_code', 'latitude', 'longitude']) this.sourceForm.elements[field].value = source[field] ?? '';
  }
  sourceTypeChanged() {
    const isYouTube = this.sourceType.value === 'youtube';
    document.getElementById('youtube-url-label').hidden = !isYouTube;
    this.youtubeUrl.required = isYouTube;
    if (!isYouTube) this.youtubeUrl.value = '';
  }
  sourceModeChanged() {
    const editing = this.sourceMode.value === 'edit';
    document.getElementById('source-choose-label').hidden = !editing;
    this.sourceId.readOnly = editing;
    if (editing) this.fillSourceForm();else {
      this.sourceForm.reset();
      this.sourceMode.value = 'add';
      this.sourceId.readOnly = false;
      this.sourceTypeChanged();
    }
    this.updateCaptureStatus();
  }
  async refreshSources(preferred = '') {
    const data = await this.adminRequest('/api/admin/sources');
    this.adminSources = data.sources;
    this.sourceChoose.replaceChildren();
    for (const source of this.adminSources) {
      const option = document.createElement('option');
      option.value = source.source_id;
      option.textContent = `${source.source_id}${source.location_name ? ' · ' + source.location_name : ''}`;
      this.sourceChoose.append(option);
    }
    if (preferred) this.sourceChoose.value = preferred;
    if (this.sourceMode.value === 'edit') this.fillSourceForm();
    this.updateCaptureStatus();
  }
  updateCaptureStatus() {
    const status = document.getElementById('source-capture-status');
    const id = this.sourceMode.value === 'edit' ? this.sourceChoose.value : this.sourceId.value.trim();
    const source = this.adminSources.find(item => item.source_id === id);
    if (!source) {
      status.textContent = 'Save or select a source to check its capture.';
      return;
    }
    if (!source.latest_sample_at) {
      status.textContent = `${id}: No captured samples in the search database yet. Check the camera backend logs for YouTube frame or inference errors.`;
    } else {
      const time = new Date(source.latest_sample_at);
      const when = Number.isNaN(time.getTime()) ? source.latest_sample_at : time.toLocaleString();
      status.textContent = `${id}: ${source.samples_last_hour} sample(s) in the last hour. Latest: ${when}. Search also filters by the time range in your query.`;
    }
  }
}