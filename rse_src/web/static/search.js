export class SearchController {
  constructor() {
    this.showSingapore = this.showSingapore.bind(this);
    this.stopSlowSearchTimer = this.stopSlowSearchTimer.bind(this);
    this.keepPanelOnScreen = this.keepPanelOnScreen.bind(this);
    this.stopDragging = this.stopDragging.bind(this);
    this.setStatus = this.setStatus.bind(this);
    this.validCoordinates = this.validCoordinates.bind(this);
    this.copyPostal = this.copyPostal.bind(this);
    this.selectSource = this.selectSource.bind(this);
    this.field = this.field.bind(this);
    this.clearResults = this.clearResults.bind(this);
    this.resetSearch = this.resetSearch.bind(this);
    this.render = this.render.bind(this);
    this.form = document.getElementById('search-form');
    this.queryInput = document.getElementById('query');
    this.searchButton = document.getElementById('search-button');
    this.status = document.getElementById('status');
    this.summary = document.getElementById('summary');
    this.results = document.getElementById('results');
    this.panel = document.getElementById('search-panel');
    this.dragHandle = document.getElementById('drag-handle');
    this.singaporeBounds = L.latLngBounds([[1.15, 103.58], [1.48, 104.10]]);
    this.map = L.map('map', {
      zoomControl: false
    });
    this.showSingapore();
    L.control.zoom({
      position: 'bottomright'
    }).addTo(this.map);
    document.getElementById('map-home').addEventListener('click', this.showSingapore);
    L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
      maxZoom: 19,
      attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
    }).addTo(this.map);
    this.markers = new Map();
    this.cards = new Map();
    this.selected = null;
    this.searchGeneration = 0;
    this.pendingRequest = null;
    this.slowSearchTimer = null;
    this.drag = null;
    this.dragHandle.addEventListener('pointerdown', event => {
      if (event.button !== 0 && event.pointerType === 'mouse') return;
      const rect = this.panel.getBoundingClientRect();
      this.drag = {
        x: event.clientX - rect.left,
        y: event.clientY - rect.top
      };
      this.dragHandle.setPointerCapture(event.pointerId);
      event.preventDefault();
    });
    this.dragHandle.addEventListener('pointermove', event => {
      if (!this.drag) return;
      const margin = 8;
      this.panel.style.left = `${Math.min(Math.max(margin, event.clientX - this.drag.x), Math.max(margin, innerWidth - this.panel.offsetWidth - margin))}px`;
      this.panel.style.top = `${Math.min(Math.max(margin, event.clientY - this.drag.y), Math.max(margin, innerHeight - this.panel.offsetHeight - margin))}px`;
    });
    this.dragHandle.addEventListener('pointerup', this.stopDragging);
    this.dragHandle.addEventListener('pointercancel', this.stopDragging);
    window.addEventListener('resize', this.keepPanelOnScreen);
    // The native clear (×) fires a search event; input also covers keyboard deletion.
    this.queryInput.addEventListener('search', () => {
      if (!this.queryInput.value.trim()) this.resetSearch();
    });
    this.queryInput.addEventListener('input', () => {
      if (!this.queryInput.value.trim()) this.resetSearch();
    });
    this.form.addEventListener('submit', async event => {
      event.preventDefault();
      const query = this.queryInput.value.trim();
      if (!query) return;
      const generation = ++this.searchGeneration;
      this.stopSlowSearchTimer();
      this.pendingRequest?.abort();
      const controller = new AbortController();
      this.pendingRequest = controller;
      this.clearResults();
      this.searchButton.disabled = true;
      this.setStatus('Searching ...');
      this.slowSearchTimer = setTimeout(() => {
        if (generation === this.searchGeneration && !controller.signal.aborted) this.setStatus('Still looking for best matches ...');
        this.slowSearchTimer = null;
      }, 10000);
      try {
        const response = await fetch('/api/search', {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json'
          },
          body: JSON.stringify({
            query
          }),
          signal: controller.signal
        });
        const data = await response.json();
        if (generation !== this.searchGeneration) return;
        if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
        this.render(data);
      } catch (error) {
        if (generation === this.searchGeneration && error.name !== 'AbortError') this.setStatus(`Search failed: ${error.message}`, true);
      } finally {
        if (generation === this.searchGeneration) this.stopSlowSearchTimer();
        if (generation === this.searchGeneration) {
          this.pendingRequest = null;
          this.searchButton.disabled = false;
        }
      }
    });
  }
  showSingapore() {
    this.map.fitBounds(this.singaporeBounds, {
      padding: [20, 20]
    });
  }
  stopSlowSearchTimer() {
    if (this.slowSearchTimer !== null) clearTimeout(this.slowSearchTimer);
    this.slowSearchTimer = null;
  }
  keepPanelOnScreen() {
    const rect = this.panel.getBoundingClientRect();
    const margin = 8;
    const left = Math.min(Math.max(margin, rect.left), Math.max(margin, innerWidth - rect.width - margin));
    const top = Math.min(Math.max(margin, rect.top), Math.max(margin, innerHeight - rect.height - margin));
    this.panel.style.left = `${left}px`;
    this.panel.style.top = `${top}px`;
  }
  stopDragging() {
    this.drag = null;
  }
  setStatus(message, isError = false) {
    this.status.textContent = message;
    this.status.classList.toggle('error', isError);
  }
  validCoordinates(location) {
    const lat = Number(location?.latitude),
      lng = Number(location?.longitude);
    if (location?.latitude == null || location?.longitude == null || !Number.isFinite(lat) || !Number.isFinite(lng) || lat < -90 || lat > 90 || lng < -180 || lng > 180) return null;
    return [lat, lng];
  }
  async copyPostal(postal, sourceId) {
    try {
      await navigator.clipboard.writeText(postal);
      if (this.selected === sourceId) this.setStatus(`Copied postal code ${postal}.`);
    } catch (error) {
      if (this.selected === sourceId) this.setStatus('Could not copy postal code. Check clipboard permission.', true);
    }
  }
  selectSource(sourceId, moveMap = true) {
    if (this.selected !== null) {
      this.cards.get(this.selected)?.classList.remove('active');
      this.markers.get(this.selected)?.setStyle({
        color: '#ffffff',
        fillColor: '#db3b34',
        radius: 9,
        weight: 2
      });
      this.markers.get(this.selected)?.bringToFront();
    }
    this.selected = sourceId;
    const card = this.cards.get(sourceId),
      marker = this.markers.get(sourceId);
    this.setStatus('Result selected. Select it again to copy its postal code.');
    card?.classList.add('active');
    card?.scrollIntoView({
      block: 'nearest',
      behavior: 'smooth'
    });
    if (marker) {
      marker.setStyle({
        color: '#ffffff',
        fillColor: '#139e64',
        radius: 15,
        weight: 3
      });
      marker.bringToFront();
      if (moveMap) this.map.flyTo(marker.getLatLng(), Math.max(this.map.getZoom(), 14), {
        duration: .6
      });
    } else if (moveMap) this.showSingapore();
  }
  field(parent, label, value) {
    const row = document.createElement('div');
    const strong = document.createElement('strong');
    strong.textContent = `${label} `;
    row.append(strong, document.createTextNode(value));
    parent.append(row);
  }
  clearResults() {
    for (const marker of this.markers.values()) this.map.removeLayer(marker);
    this.markers.clear();
    this.cards.clear();
    this.selected = null;
    this.results.replaceChildren();
    this.results.hidden = true;
    this.summary.textContent = '';
    this.summary.hidden = true;
    this.panel.classList.remove('expanded');
    requestAnimationFrame(this.keepPanelOnScreen);
  }
  resetSearch() {
    this.searchGeneration++;
    this.stopSlowSearchTimer();
    this.pendingRequest?.abort();
    this.pendingRequest = null;
    this.searchButton.disabled = false;
    this.clearResults();
    this.setStatus('Enter a query to search.');
  }
  render(data) {
    this.clearResults();
    const sources = Array.isArray(data.sources) ? data.sources : [];
    if (!sources.length) {
      this.setStatus((data.warnings || []).join(' ') || 'No images available in the selected time window.');
      return;
    }
    const bounds = [];
    sources.forEach((source, index) => {
      const location = source.location || {};
      const id = String(source.source_id ?? `result-${index}`);
      const name = location.location_name || id;
      const rawScore = Number(source.mean_score);
      const percent = Number.isFinite(rawScore) ? Math.max(0, Math.min(100, rawScore * 100)) : 0;
      const hue = percent * 1.2;
      const color = `hsl(${hue} 73% 38%)`;
      const card = document.createElement('div');
      card.className = 'card';
      card.tabIndex = 0;
      card.setAttribute('role', 'button');
      card.setAttribute('aria-label', `${name}: select result; select again to copy postal code`);
      const head = document.createElement('div');
      head.className = 'card-head';
      const title = document.createElement('div');
      title.className = 'source-name';
      title.textContent = name;
      const subtitle = document.createElement('div');
      subtitle.className = 'source-id';
      subtitle.textContent = `${source.source_type || 'camera'} · ${id}`;
      head.append(title, subtitle);
      card.append(head);
      const matchRow = document.createElement('div');
      matchRow.className = 'match-row';
      const score = document.createElement('span');
      score.className = 'score';
      score.style.color = color;
      score.style.backgroundColor = `hsl(${hue} 75% 94%)`;
      score.textContent = `${percent.toFixed(1)}%`;
      const track = document.createElement('div');
      track.className = 'score-track';
      const fill = document.createElement('div');
      fill.className = 'score-fill';
      fill.style.width = `${percent}%`;
      fill.style.backgroundColor = color;
      track.append(fill);
      matchRow.append(track, score);
      card.append(matchRow);
      const details = document.createElement('div');
      details.className = 'details';
      const coordinates = this.validCoordinates(location);
      if (coordinates) this.field(details, 'Coordinates', `${coordinates[0].toFixed(6)}, ${coordinates[1].toFixed(6)}`);
      if (location.postal_code) this.field(details, 'Postal code', String(location.postal_code));
      if (!coordinates && !location.postal_code) this.field(details, 'Location', 'Not available');
      if (!coordinates && location.postal_code) this.field(details, 'Map pin', 'Coordinates unavailable');
      this.field(details, 'Samples', String(source.sample_count ?? (source.images || []).length));
      if (Array.isArray(source.observed_slots) && source.observed_slots.length) {
        const total = source.observed_slots.length + (source.missing_slots || []).length;
        this.field(details, 'Observed minutes', `${source.observed_slots.length}/${total} (missing minutes are not scored)`);
      }
      card.append(details);
      const postal = /^[0-9]{6}$/.test(String(location.postal_code ?? '')) ? String(location.postal_code) : null;
      {
        const actions = document.createElement('div');
        actions.className = 'card-actions';
        if (coordinates || postal) {
          const maps = document.createElement('a');
          maps.className = 'maps-link';
          maps.textContent = 'Open Google Maps ↗';
          maps.href = `https://www.google.com/maps/search/?api=1&query=${encodeURIComponent(coordinates ? `${coordinates[0]},${coordinates[1]}` : `${postal} Singapore`)}`;
          maps.target = '_blank';
          maps.rel = 'noopener noreferrer';
          maps.addEventListener('click', event => event.stopPropagation());
          actions.append(maps);
        } else {
          const unavailable = document.createElement('button');
          unavailable.type = 'button';
          unavailable.className = 'maps-link';
          unavailable.textContent = 'Google Maps unavailable';
          unavailable.disabled = true;
          unavailable.addEventListener('click', event => event.stopPropagation());
          actions.append(unavailable);
        }
        card.append(actions);
      }
      const gallery = document.createElement('div');
      gallery.className = 'gallery';
      const images = (Array.isArray(source.images) ? source.images : [])
        .filter(image => typeof image.image_data_url === 'string' && image.image_data_url.startsWith('data:image/jpeg;base64,'))
        .sort((a, b) => {
          const left = Date.parse(a.captured_at), right = Date.parse(b.captured_at);
          if (Number.isFinite(left) && Number.isFinite(right)) return right - left;
          return (a.age_minute ?? Infinity) - (b.age_minute ?? Infinity);
        });
      if (images.length) {
        const timeline = document.createElement('div');
        timeline.className = 'result-timeline';
        timeline.setAttribute('aria-label', 'Images ordered from present on the left to past on the right');
        const present = document.createElement('span');
        present.textContent = 'Present';
        const track = document.createElement('span');
        track.className = 'result-timeline-track';
        track.setAttribute('aria-hidden', 'true');
        const past = document.createElement('span');
        past.textContent = 'Past';
        timeline.append(present, track, past);
        card.append(timeline);
      }
      if (!images.length) {
        const empty = document.createElement('span');
        empty.className = 'gallery-empty';
        empty.textContent = 'No saved images';
        gallery.append(empty);
      } else images.forEach((image, n) => {
        const img = document.createElement('img');
        img.src = image.image_data_url;
        img.alt = `${name}, sample ${n + 1}`;
        img.title = `Captured: ${image.captured_at}; minute slot: ${image.age_minute}`;
        img.loading = 'lazy';
        const item = document.createElement('figure');
        item.className = 'gallery-item';
        const caption = document.createElement('figcaption');
        caption.textContent = Number.isInteger(image.age_minute)
          ? (image.age_minute === 0 ? 'Now' : `${image.age_minute} min ago`)
          : 'Time unavailable';
        const enlarge = document.createElement('button');
        enlarge.type = 'button';
        enlarge.className = 'gallery-image-button';
        enlarge.setAttribute('aria-label', `Enlarge ${img.alt}`);
        enlarge.addEventListener('click', event => {
          event.stopPropagation();
          if (!this.imageViewer) this.imageViewer = new ResultImageViewer();
          this.imageViewer.open(image.image_data_url, img.alt, enlarge);
        });
        enlarge.append(img);
        item.append(enlarge, caption);
        gallery.append(item);
      });
      card.append(gallery);
      const activateCard = () => {
        if (this.selected === id) {
          if (postal) this.copyPostal(postal, id);else this.setStatus('Postal code unavailable for this result.');
        } else this.selectSource(id);
      };
      card.addEventListener('click', activateCard);
      card.addEventListener('keydown', event => {
        if (event.target !== card || !['Enter', ' '].includes(event.key)) return;
        event.preventDefault();
        activateCard();
      });
      this.results.append(card);
      this.cards.set(id, card);
      if (coordinates) {
        const marker = L.circleMarker(coordinates, {
          radius: 9,
          color: '#ffffff',
          weight: 2,
          fillColor: '#db3b34',
          fillOpacity: .98
        }).addTo(this.map);
        marker.bindTooltip(name, {
          direction: 'top',
          offset: [0, -8]
        });
        marker.on('click', () => this.selectSource(id, false));
        this.markers.set(id, marker);
        bounds.push(coordinates);
      }
    });
    this.results.hidden = false;
    this.summary.hidden = false;
    this.panel.classList.add('expanded');
    requestAnimationFrame(this.keepPanelOnScreen);
    this.summary.textContent = `${sources.length} ${sources.length === 1 ? 'result' : 'results'} · ${bounds.length} map pins` +
      (data.interpretation?.approximate ? ' · Approximate matches' : '') +
      (data.interpretation?.skipped_parts?.length ? ' · Some query conditions could not be applied' : '') +
      ((data.warnings || []).length ? ` · ${data.warnings.join(' ')}` : '');
    this.setStatus('Select a result to zoom in; select it again to copy its postal code.');
    if (bounds.length === 1) this.map.setView(bounds[0], 13);else if (bounds.length > 1) this.map.fitBounds(bounds, {
      padding: [60, 60],
      maxZoom: 13
    });else this.showSingapore();
  }
}
// Shared by all result thumbnails; created on first use.
export class ResultImageViewer {
  constructor() {
    this.dialog = document.createElement('dialog');
    this.dialog.className = 'result-image-viewer';
    this.dialog.setAttribute('aria-label', 'Enlarged result image');
    this.overlay = document.createElement('div');
    this.overlay.className = 'image-viewer-overlay';
    const toolbar = document.createElement('div');
    toolbar.className = 'image-viewer-toolbar';
    toolbar.setAttribute('role', 'toolbar');
    toolbar.setAttribute('aria-label', 'Image controls');
    const button = (text, label, action) => {
      const node = document.createElement('button');
      node.type = 'button';
      node.textContent = text;
      node.setAttribute('aria-label', label);
      node.title = label;
      node.addEventListener('click', event => { event.stopPropagation(); action(); });
      toolbar.append(node);
      return node;
    };
    this.zoomIn = button('+', 'Zoom in', () => this.zoom(1.25));
    this.zoomOut = button('−', 'Zoom out', () => this.zoom(1 / 1.25));
    this.level = document.createElement('span');
    this.level.className = 'image-viewer-level';
    this.level.setAttribute('aria-live', 'polite');
    toolbar.append(this.level);
    this.closeButton = button('×', 'Close image', () => this.close());
    this.stage = document.createElement('div');
    this.stage.className = 'image-viewer-stage';
    this.image = document.createElement('img');
    this.image.draggable = false;
    this.stage.append(this.image);
    this.overlay.append(toolbar, this.stage);
    this.dialog.append(this.overlay);
    document.body.append(this.dialog);
    this.image.addEventListener('load', () => { if (this.dialog.open) this.fit(); });
    this.image.addEventListener('dragstart', event => event.preventDefault());
    this.image.addEventListener('pointerdown', event => {
      if (this.scale <= 1 || (event.pointerType === 'mouse' && event.button !== 0)) return;
      event.preventDefault();
      this.drag = { id: event.pointerId, x: event.clientX, y: event.clientY, tx: this.x, ty: this.y };
      this.image.setPointerCapture(event.pointerId);
      this.stage.classList.add('dragging');
    });
    this.image.addEventListener('pointermove', event => {
      if (!this.drag || this.drag.id !== event.pointerId) return;
      this.x = this.drag.tx + event.clientX - this.drag.x;
      this.y = this.drag.ty + event.clientY - this.drag.y;
      this.paint();
    });
    ['pointerup', 'pointercancel', 'lostpointercapture'].forEach(type => {
      this.image.addEventListener(type, () => this.endDrag());
    });
    // Image clicks and toolbar clicks stay open; every surrounding area closes.
    this.dialog.addEventListener('click', event => {
      event.stopPropagation();
      if (event.target === this.dialog || event.target === this.overlay || event.target === this.stage) this.close();
    });
    this.dialog.addEventListener('cancel', event => { event.preventDefault(); this.close(); });
    this.dialog.addEventListener('close', () => { if (!this.dialog.open) this.restorePage(); });
    window.addEventListener('resize', () => {
      if (this.dialog.open) { this.endDrag(); this.fit(); }
    });
  }

  open(src, alt, trigger) {
    if (!this.dialog.open) {
      this.previousOverflow = document.body.style.overflow;
      document.body.style.overflow = 'hidden';
      this.trigger = trigger || document.activeElement;
      this.dialog.showModal();
    }
    this.endDrag();
    this.scale = 1;
    this.baseWidth = this.baseHeight = 0;
    this.x = this.y = 0;
    this.image.style.visibility = 'hidden';
    this.image.alt = alt;
    this.image.src = src;
    this.paint();
    this.fit();
    this.closeButton.focus();
  }

  fit() {
    const width = this.stage.clientWidth, height = this.stage.clientHeight;
    if (!this.image.naturalWidth || !this.image.naturalHeight || !width || !height) return;
    const ratio = Math.min(width / this.image.naturalWidth, height / this.image.naturalHeight);
    this.baseWidth = this.image.naturalWidth * ratio;
    this.baseHeight = this.image.naturalHeight * ratio;
    this.image.style.width = `${this.baseWidth}px`;
    this.image.style.height = `${this.baseHeight}px`;
    this.image.style.visibility = 'visible';
    this.paint();
  }

  zoom(factor) {
    this.endDrag();
    this.scale = Math.min(5, Math.max(1, this.scale * factor));
    if (Math.abs(this.scale - 1) < 0.001) this.scale = 1;
    this.paint();
  }

  paint() {
    const maxX = Math.max(0, (this.baseWidth * this.scale - this.stage.clientWidth) / 2);
    const maxY = Math.max(0, (this.baseHeight * this.scale - this.stage.clientHeight) / 2);
    this.x = Math.max(-maxX, Math.min(maxX, this.x));
    this.y = Math.max(-maxY, Math.min(maxY, this.y));
    this.image.style.transform = `translate(${this.x}px, ${this.y}px) scale(${this.scale})`;
    this.stage.classList.toggle('zoomed', this.scale > 1);
    this.zoomOut.disabled = this.scale <= 1;
    this.zoomIn.disabled = this.scale >= 5;
    this.level.textContent = `${Math.round(this.scale * 100)}%`;
  }

  endDrag() {
    const drag = this.drag;
    this.drag = null;
    if (drag && this.image.hasPointerCapture(drag.id)) this.image.releasePointerCapture(drag.id);
    this.stage.classList.remove('dragging');
  }

  restorePage() {
    if (this.previousOverflow === undefined) return;
    document.body.style.overflow = this.previousOverflow;
    this.previousOverflow = undefined;
    if (this.trigger?.isConnected) this.trigger.focus({ preventScroll: true });
  }

  close() {
    this.endDrag();
    if (this.dialog.open) this.dialog.close();
    this.restorePage();
  }
}
