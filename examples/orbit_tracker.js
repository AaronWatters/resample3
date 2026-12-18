(function (global) {
  'use strict';

  function OrbitTracker(element, callback) {
    if (!element || typeof element.addEventListener !== 'function') {
      throw new TypeError('OrbitTracker requires a DOM element');
    }
    if (callback != null && typeof callback !== 'function') {
      throw new TypeError('OrbitTracker callback must be a function');
    }

    this.element = element;
    this.callback = callback || null;
    this._destroyed = false;
    this._activePointerId = null;
    this._startX = 0;
    this._startY = 0;
    this._dragRect = null;

    this._onPointerDown = this._handlePointerDown.bind(this);
    this._onPointerMove = this._handlePointerMove.bind(this);
    this._onPointerUp = this._handlePointerUp.bind(this);
    this._onPointerCancel = this._handlePointerCancel.bind(this);
    this._onLostPointerCapture = this._handleLostPointerCapture.bind(this);
    this._onWheel = this._handleWheel.bind(this);

    element.addEventListener('pointerdown', this._onPointerDown);
    element.addEventListener('pointermove', this._onPointerMove);
    element.addEventListener('pointerup', this._onPointerUp);
    element.addEventListener('pointercancel', this._onPointerCancel);
    element.addEventListener('lostpointercapture', this._onLostPointerCapture);
    element.addEventListener('wheel', this._onWheel, { passive: false });
  }

  OrbitTracker.prototype._isDragActive = function () {
    return this._activePointerId !== null;
  };

  OrbitTracker.prototype._isAcceptedPointerDown = function (event) {
    if (event.pointerType === 'touch') {
      return true;
    }
    return event.button === 0;
  };

  OrbitTracker.prototype._measure = function () {
    var rect = this.element.getBoundingClientRect();
    var width = rect.width;
    var height = rect.height;
    if (!(width > 0) || !(height > 0)) {
      return null;
    }
    return { width: width, height: height };
  };

  OrbitTracker.prototype._emit = function (payload) {
    if (typeof this.callback === 'function') {
      var emitted = { action: payload.action, width: payload.width, height: payload.height };
      if (payload.action === 'scroll') {
        emitted.delta = payload.delta;
        emitted.deltaMode = payload.deltaMode;
      } else {
        emitted.dx = payload.dx;
        emitted.dy = payload.dy;
      }
      this.callback(emitted);
    }
  };

  OrbitTracker.prototype._clearDragState = function () {
    this._activePointerId = null;
    this._startX = 0;
    this._startY = 0;
    this._dragRect = null;
  };

  OrbitTracker.prototype._buildMovePayload = function (action, clientX, clientY) {
    var rect = this._dragRect;
    var width = rect.width;
    var height = rect.height;
    return {
      action: action,
      dx: (clientX - this._startX) / width,
      dy: (clientY - this._startY) / height,
      width: width,
      height: height
    };
  };

  OrbitTracker.prototype._handlePointerDown = function (event) {
    if (this._destroyed || this._isDragActive() || !this._isAcceptedPointerDown(event)) {
      return;
    }

    var measured = this._measure();
    if (!measured) {
      return;
    }

    this._activePointerId = event.pointerId;
    this._startX = event.clientX;
    this._startY = event.clientY;
    this._dragRect = measured;

    try {
      this.element.setPointerCapture(event.pointerId);
    } catch (e) {
      this._clearDragState();
    }
  };

  OrbitTracker.prototype._handlePointerMove = function (event) {
    if (this._destroyed || event.pointerId !== this._activePointerId || !this._dragRect) {
      return;
    }

    this._emit(this._buildMovePayload('move', event.clientX, event.clientY));
  };

  OrbitTracker.prototype._handlePointerUp = function (event) {
    if (this._destroyed || event.pointerId !== this._activePointerId || !this._dragRect) {
      return;
    }

    var payload = this._buildMovePayload('move to', event.clientX, event.clientY);
    this._clearDragState();
    this._emit(payload);
  };

  OrbitTracker.prototype._handlePointerCancel = function (event) {
    if (this._destroyed || event.pointerId !== this._activePointerId) {
      return;
    }
    this._clearDragState();
  };

  OrbitTracker.prototype._handleLostPointerCapture = function (event) {
    if (this._destroyed || event.pointerId !== this._activePointerId) {
      return;
    }
    this._clearDragState();
  };

  OrbitTracker.prototype._handleWheel = function (event) {
    if (this._destroyed) {
      return;
    }

    var measured = this._measure();
    if (!measured) {
      return;
    }

    event.preventDefault();
    this._emit({
      action: 'scroll',
      delta: event.deltaY,
      deltaMode: event.deltaMode,
      width: measured.width,
      height: measured.height
    });
  };

  OrbitTracker.prototype.destroy = function () {
    if (this._destroyed) {
      return;
    }

    if (this._isDragActive()) {
      var pointerId = this._activePointerId;
      try {
        if (this.element.hasPointerCapture && this.element.hasPointerCapture(pointerId)) {
          this.element.releasePointerCapture(pointerId);
        }
      } catch (e) {
      }
      this._clearDragState();
    }

    this.element.removeEventListener('pointerdown', this._onPointerDown);
    this.element.removeEventListener('pointermove', this._onPointerMove);
    this.element.removeEventListener('pointerup', this._onPointerUp);
    this.element.removeEventListener('pointercancel', this._onPointerCancel);
    this.element.removeEventListener('lostpointercapture', this._onLostPointerCapture);
    this.element.removeEventListener('wheel', this._onWheel, { passive: false });

    this._destroyed = true;
  };

  global.OrbitTracker = OrbitTracker;
})(window);
