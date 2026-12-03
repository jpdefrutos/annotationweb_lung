var g_backgroundImage;
var g_paint = false;
var g_subsequenceLabels = {};
var g_frameNr;
var g_BBx;
var g_BBy;
var g_BBx2;
var g_BBy2;
var g_boxes = {};
var g_minimumSize = 10;
var g_move = false;
var g_resize = false;
var g_invalidBoxNr = 999999;
var g_currentBox = g_invalidBoxNr;
var g_cornerSize = 20;
var g_hoverX = null;
var g_hoverY = null;
var g_undoStack = []; // {type: 'add'|'remove', frame_nr, box, index}, {type: 'removeMany', removed}, {type: 'custom', undo}
var g_dragStart = null; // box geometry when a move/resize started, for undo
var g_hydrationBoxes = []; // Saved boxes from the server, applied once real canvas size is known
var g_boxClipboard = []; // Boxes saved via copyAllBoxes(), for pasting onto a non-adjacent frame
// Stamps for copyBoxesToFrame, in memory only: box.adjusted = when the box was
// last drawn, moved or resized by hand (it may then replace same-named boxes
// when copied); box.changed = that, or when it was accepted from a suggestion
// (a box changed later than the copied box was adjusted is kept).
var g_adjustCounter = 0;

function getCurrentLabel() {
    var input = document.getElementById('boxLabel');
    return input ? input.value.trim() : '';
}

// Position clamped to the image bounds, so dragging the mouse past the edge of
// the frame (which happens often when a box needs to reach the frame's actual
// edge) still resolves to a position exactly on that edge, instead of requiring
// the cursor to land on the exact last pixel of the image.
function clampedMousePos(e, canvas) {
    var pos = mousePos(e, canvas);
    pos.x = clamp(pos.x, 0, g_canvasWidth);
    pos.y = clamp(pos.y, 0, g_canvasHeight);
    return pos;
}

function applyDragMove(pos) {
    if (g_paint) {
        g_BBx2 = pos.x;
        g_BBy2 = pos.y;
        redrawSequence();
        return;
    }
    var xDiff = pos.x - g_BBx;
    var yDiff = pos.y - g_BBy;
    g_BBx = pos.x;
    g_BBy = pos.y;
    if (g_move) {
        moveBox(g_currentBox, xDiff, yDiff);
    } else if (g_resize) {
        resizeBox(g_currentBox, xDiff, yDiff);
    }
}

function finishDrag() {
    if (g_move || g_resize) {
        g_move = false;
        g_resize = false;
        recordDragUndo();
        return;
    }
    if (g_paint) {
        g_paint = false;
        g_annotationHasChanged = true;
        var drawn = addBox(g_currentFrameNr, g_BBx, g_BBy, g_BBx2, g_BBy2, getCurrentLabel());
        // drawn by hand: a copied adjusted box from before must not replace it
        // (Ctrl+Z removes the box, and the mark with it)
        if (drawn) drawn.adjusted = drawn.changed = ++g_adjustCounter;
        refreshSuggestionNames();
        redrawSequence();
    }
}

function setupSegmentation() {
    var canvas = document.getElementById('canvas');

    $('#canvas').mousedown(function(e) {
        var pos = mousePos(e, this);
        g_BBx = pos.x;
        g_BBy = pos.y;
        // Shift+drag always draws a new box, even on top of a suggestion or an
        // existing box (which would otherwise be selected or moved)
        var inside = e.shiftKey ? { isInside: false } : isInsideBox(pos.x, pos.y);
        // A suggestion smaller than the box under the cursor (e.g. a nested
        // child inside an accepted parent) wins, so it can be selected without
        // moving the parent first (proposals.js)
        var proposal = e.shiftKey || !suggestionsLoaded() ? null : proposalUnderCursor(pos.x, pos.y, inside);
        if (proposal) {
            // Without this the browser's default mousedown action moves the
            // focus away from the Name field that selectProposal just focused,
            // so typing and Enter (Accept track) would go nowhere.
            e.preventDefault();
            selectProposal(proposal);
            return;
        }
        if (inside.isInside) {
            g_currentBox = inside.boxNr;
            var dragged = g_boxes[g_currentFrameNr][inside.boxNr];
            showBoxLabel(dragged);
            g_dragStart = {box: dragged, x: dragged.x, y: dragged.y,
                           width: dragged.width, height: dragged.height};
            if (inside.isInsideCorner)
                g_resize = true;
            else
                g_move = true;
            return;
        }
        if (suggestionsLoaded() && g_selectedProposal)
            selectProposal(null);
        if (!getCurrentLabel()) {
            var el = document.getElementById('boxLabel');
            if (el) { el.style.outline = '2px solid red'; setTimeout(function(){ el.style.outline = ''; }, 1000); }
            return;
        }
        g_paint = true;
    });

    $('#canvas').mousemove(function(e) {
        var pos = clampedMousePos(e, this);
        g_hoverX = pos.x;
        g_hoverY = pos.y;
        applyDragMove(pos);
        if (!suggestionsLoaded())
            return;
        if (g_paint || g_move || g_resize)
            hideProposalHover();
        else
            updateProposalHover(e, pos.x, pos.y);
    });

    $('#canvas').mouseup(function(e) {
        finishDrag();
    });

    $('#canvas').mouseleave(function(e) {
        g_hoverX = null;
        g_hoverY = null;
        if (suggestionsLoaded())
            hideProposalHover();
    });

    // The handlers above only fire while the cursor is over the canvas, so
    // dragging past the edge of the frame would otherwise freeze the box at
    // whatever position was last inside the canvas. These document-level
    // fallbacks keep an in-progress paint/move/resize going (clamped to the
    // image bounds) once the cursor leaves the canvas, and let releasing the
    // mouse anywhere - not just back over the canvas - end the drag.
    $(document).mousemove(function(e) {
        if (e.target === canvas) return; // already handled above
        if (!g_paint && !g_move && !g_resize) return;
        applyDragMove(clampedMousePos(e, canvas));
    });

    $(document).mouseup(function(e) {
        if (e.target === canvas) return; // already handled above
        finishDrag();
    });

    // A drag released outside the browser window (e.g. alt-tab) never fires
    // mouseup at all; drop it instead of leaving g_paint/g_move/g_resize stuck.
    $(window).on('blur', function() {
        g_paint = false;
        if (g_move || g_resize) {
            // the move so far stays: give it its undo step and mark the change
            g_move = false;
            g_resize = false;
            recordDragUndo();
        }
    });

    $('#canvas').dblclick(function(e) {
        var pos = mousePos(e, this);
        var inside = isInsideBox(pos.x, pos.y);
        var proposal = suggestionsLoaded() ? proposalUnderCursor(pos.x, pos.y, inside) : null;
        if (proposal)
            rejectProposal(proposal);
        else if (inside.isInside)
            removeBox(inside.boxNr);
    });

    // Ctrl+D: delete the box under the mouse pointer (alternative to double-click)
    $(document).keydown(function(e) {
        if (e.ctrlKey && e.which === 68) {
            if (typingInField(e))
                return;
            e.preventDefault();
            if (g_hoverX === null || g_hoverY === null)
                return;
            var inside = isInsideBox(g_hoverX, g_hoverY);
            var proposal = suggestionsLoaded() ? proposalUnderCursor(g_hoverX, g_hoverY, inside) : null;
            if (proposal)
                rejectProposal(proposal);
            else if (inside.isInside)
                removeBox(inside.boxNr);
        }
    });

    // Ctrl+Z: undo the last added or deleted box
    $(document).keydown(function(e) {
        if (e.ctrlKey && e.which === 90) {
            if (typingInField(e))
                return;
            e.preventDefault();
            undoLastBoxAction();
        }
    });

    $('#clearButton').click(function() {
        g_annotationHasChanged = true;
        var hadBoxes = Object.keys(g_boxes).filter(function(f) { return g_boxes[f].length > 0; });
        g_boxes = {};
        hadBoxes.forEach(dropKeyFrameIfEmpty);
        g_undoStack = [];
        $('#slider').slider('value', g_frameNr);
        refreshSuggestionNames();
        redrawSequence();
        rebuildLabelDropdown();
    });

    // Selecting an existing label loads it into the "Label for new boxes" field so it can be
    // tweaked (e.g. picking "1,2,1,1" to then edit into "1,2,1,2") rather than
    // retyped from scratch. Select the text so retyping the differing part is a
    // single keystroke away.
    $('#usedLabelsSelect').change(function() {
        var val = $(this).val();
        if (!val) return;
        setDeleteRange(val, g_currentFrameNr);
        var boxLabelInput = document.getElementById('boxLabel');
        boxLabelInput.value = val;
        boxLabelInput.focus();
        boxLabelInput.select();
    });

    $('#renameLabelButton').click(function() {
        renameSelectedLabel();
    });
    $('#wholeVideoRangeButton').click(setWholeVideoRange);
    $('#deleteLabelButton').click(function() {
        deleteSelectedLabel();
    });

    rebuildLabelDropdown();

    // Ctrl+C: copy current frame's boxes to the next frame
    // Ctrl+Shift+C: copy current frame's boxes to the previous frame
    $(document).keydown(function(e) {
        if (e.ctrlKey && e.which === 67) {
            if (typingInField(e)) // Don't hijack normal text copy (e.g. boxLabel field)
                return;
            e.preventDefault();
            if (e.shiftKey)
                copyToPrevious();
            else
                copyToNext();
        }
    });

    // Ctrl+Shift+A: copy all boxes on the current frame to the clipboard
    // Ctrl+Shift+V: paste all boxes from the clipboard onto the current frame
    // (avoids Alt-based combos: Ctrl+Alt is indistinguishable from AltGr on many
    // European keyboard layouts and would misfire there)
    $(document).keydown(function(e) {
        if (e.ctrlKey && e.shiftKey && (e.which === 65 || e.which === 86)) {
            if (typingInField(e))
                return;
            e.preventDefault();
            if (e.which === 65)
                copyAllBoxes();
            else
                pasteAllBoxes();
        }
    });

    try { redrawSequence(); } catch(e) {}
    try {
        setupProposals();
    } catch(e) {
        console.error('Box suggestions could not start', e);
    }
}

// True once the user has started using the suggestion Name field themselves
// (typed, pasted, clicked into it, selected text with the keyboard); false
// again when a suggestion is selected or the selection is cleared. See proposals.js.
var g_proposalNameInUse = false;

// True while the user is typing in a text field, where Ctrl+C / Ctrl+D / Ctrl+Z
// etc. keep their normal meaning. The suggestion Name field gets focus whenever
// a suggestion is selected, so there the box shortcuts keep working until the
// user starts using the field (then Ctrl+Z undoes the typing, not a box action).
function typingInField(e) {
    if (e.target.id === 'proposalName') return g_proposalNameInUse;
    // text-type fields only (isTextEntry, annotationweb.js): after clicking a
    // checkbox or button the box shortcuts keep working
    return isTextEntry(e.target);
}

function isInsideBox(x, y) {
    var boxNr = g_invalidBoxNr;
    var isInside = false;
    var isInsideCorner = false;
    if (g_currentFrameNr in g_boxes) {
        for (var i = 0; i < g_boxes[g_currentFrameNr].length; ++i) {
            var box = g_boxes[g_currentFrameNr][i];
            if (x >= box.x && x <= box.x + box.width && y >= box.y && y <= box.y + box.height) {
                isInside = true;
                if (!isInsideCorner)
                    boxNr = i;
                if (x >= box.x + box.width - g_cornerSize && y >= box.y + box.height - g_cornerSize)
                    isInsideCorner = true;
            }
        }
    }
    return { isInside: isInside, boxNr: boxNr, isInsideCorner: isInsideCorner };
}

// A key frame whose last box is deleted stops being a key frame, else it
// would be saved as an annotated frame with no boxes. Key frames that never
// had a box (e.g. added with Add frame to mark "no opening here") are kept,
// since no box is deleted there. Returns true if the mark was removed.
function dropKeyFrameIfEmpty(frame_nr) {
    var f = parseInt(frame_nr, 10);
    if ((g_boxes[f] || []).length > 0 || g_targetFrames.indexOf(f) === -1) return false;
    removeKeyFrame(f);
    return true;
}

function removeBox(boxNr, updateDropdown) {
    if (updateDropdown === undefined) updateDropdown = true;
    var frame_nr = g_currentFrameNr;
    var removed = g_boxes[frame_nr].splice(boxNr, 1)[0];
    if (removed)
        g_undoStack.push({type: 'remove', frame_nr: frame_nr, box: removed, index: boxNr,
                          keyFrameDropped: dropKeyFrameIfEmpty(frame_nr)});
    g_annotationHasChanged = true;
    refreshSuggestionNames();
    redrawSequence();
    if (updateDropdown)
        rebuildLabelDropdown();
}

// Deletes every box on the current frame, one at a time via removeBox() so each
// is pushed onto the undo stack individually - Ctrl+Z undoes them one by one,
// same as deleting them by hand. The dropdown is only rebuilt once at the end
// rather than after each removal, since rebuildLabelDropdown() rescans every
// box on every frame and doing that per-box makes bulk deletion quadratic.
function deleteAllBoxesInFrame() {
    var boxes = g_boxes[g_currentFrameNr];
    if (!boxes || boxes.length === 0) return;
    if (!confirm('Delete all ' + boxes.length + ' box(es) on this frame?')) return;
    for (var i = boxes.length - 1; i >= 0; i--) {
        removeBox(i, false);
    }
    rebuildLabelDropdown();
}

function undoLastBoxAction() {
    var action = g_undoStack.pop();
    if (!action) return;
    if (action.type === 'custom') {
        // Multi-step actions from other scripts (e.g. Accept track) undo themselves.
        action.undo();
        if (action.boxes !== false)     // not for suggestion-only steps (reject, rename track)
            g_annotationHasChanged = true;
        refreshSuggestionNames();
        redrawSequence();
        rebuildLabelDropdown();
        return;
    }
    if (action.type !== 'removeMany' && !(action.frame_nr in g_boxes))
        g_boxes[action.frame_nr] = [];
    if (action.type === 'add') {
        var idx = g_boxes[action.frame_nr].indexOf(action.box);
        if (idx !== -1)
            g_boxes[action.frame_nr].splice(idx, 1);
        if (action.newKeyFrame)         // the box made it a key frame: undo that too
            dropKeyFrameIfEmpty(action.frame_nr);
    } else if (action.type === 'remove') {
        var insertAt = Math.min(action.index, g_boxes[action.frame_nr].length);
        g_boxes[action.frame_nr].splice(insertAt, 0, action.box);
        if (action.keyFrameDropped)
            addKeyFrame(action.frame_nr);
    } else if (action.type === 'removeMany') {
        // Put back in reverse removal order so each index is valid again.
        for (var r = action.removed.length - 1; r >= 0; r--) {
            var item = action.removed[r];
            if (!(item.frame_nr in g_boxes))
                g_boxes[item.frame_nr] = [];
            var at = Math.min(item.index, g_boxes[item.frame_nr].length);
            g_boxes[item.frame_nr].splice(at, 0, item.box);
        }
        (action.keyFrames || []).forEach(function(f) { addKeyFrame(f); });
    }
    g_annotationHasChanged = true;
    refreshSuggestionNames();
    if (action.type === 'removeMany' || action.frame_nr === g_currentFrameNr)
        redrawSequence();
    rebuildLabelDropdown();
}

// Numeric-alphabetical sort of comma-separated segments, compared segment by
// segment as numbers rather than as plain strings, so e.g. "1,2" < "1,10"
// (a plain string compare would put "1,10" first). A label that is an exact
// prefix of another (e.g. "1" vs "1,1") sorts first.
// e.g. "1" < "1,1" < "1,2" < "1,2,1" < "1,10" < "2"
function compareLabels(a, b) {
    var as = a.split(',');
    var bs = b.split(',');
    var len = Math.min(as.length, bs.length);
    for (var i = 0; i < len; i++) {
        var an = parseInt(as[i], 10);
        var bn = parseInt(bs[i], 10);
        if (!isNaN(an) && !isNaN(bn) && an !== bn) return an - bn;
        if (as[i] !== bs[i]) return as[i] < bs[i] ? -1 : 1;
    }
    return as.length - bs.length;
}

function getUsedLabels() {
    var seen = {};
    for (var frame_nr in g_boxes) {
        var boxesInFrame = g_boxes[frame_nr];
        for (var i = 0; i < boxesInFrame.length; i++) {
            if (boxesInFrame[i].label)
                seen[boxesInFrame[i].label] = true;
        }
    }
    return Object.keys(seen).sort(compareLabels);
}

// The "Used labels" dropdown is just a shortcut to fill in the "Label for new boxes" field
// (see the change handler above) - it doesn't gate what can be drawn. The Box
// label field always accepts free text, and drawing a box with a label that
// hasn't been used before on this video simply creates it, picking up a color
// from stringToColor() the same way any other new label does.
function rebuildLabelDropdown() {
    var select = document.getElementById('usedLabelsSelect');
    if (!select) return;
    var currentValue = select.value;
    var labels = getUsedLabels();

    select.innerHTML = '';
    for (var i = 0; i < labels.length; i++) {
        var option = document.createElement('option');
        option.value = labels[i];
        option.textContent = labels[i];
        select.appendChild(option);
    }

    if (labels.indexOf(currentValue) !== -1) {
        select.value = currentValue;
    } else {
        // Nothing chosen yet, or the selected label is gone (e.g. all its
        // boxes were deleted): select nothing rather than silently the first
        // label, so Delete boxes cannot delete a label nobody picked.
        var blank = document.createElement('option');
        blank.value = '';
        blank.textContent = '';
        select.insertBefore(blank, select.firstChild);
        select.value = '';
    }
}

// The section of a label that starts on frame `start`: the consecutive frames
// from `start` up to (not including) the first frame without that label.
// Empty if `start` itself has no box with the label.
function labelSectionFrom(label, start) {
    var frames = [];
    for (var f = start; labelExistsInFrame(f, label); f++)
        frames.push(f);
    return frames;
}

// The From/To frame range shared by Rename label and Delete boxes, or null
// (after telling the user) if it is not filled in correctly.
function labelFrameRange() {
    var from = parseInt($('#labelFromFrame').val(), 10);
    var to = parseInt($('#labelToFrame').val(), 10);
    if (isNaN(from) || isNaN(to) || to < from) {
        alert('Enter the frame range: From frame must be a number and To frame the same or later. ' +
              'Clicking a box fills it in.');
        return null;
    }
    return {from: from, to: to, text: from === to ? 'frame ' + from : 'frames ' + from + '–' + to};
}

// Renames the label selected in Used labels on the frames in the From/To range
// (both included). A frame that already has a box with the new name keeps its
// old-named box, to avoid two boxes with the same name. One Ctrl+Z undoes.
function renameSelectedLabel() {
    var select = document.getElementById('usedLabelsSelect');
    if (!select) return;
    var oldLabel = select.value;
    if (!oldLabel) {
        alert('Select the label to rename, or click one of its boxes.');
        return;
    }
    var range = labelFrameRange();
    if (!range) return;
    var inRange = function(fn) { var n = parseInt(fn, 10); return n >= range.from && n <= range.to; };

    var count = 0;
    for (var cf in g_boxes)
        if (inRange(cf) && labelExistsInFrame(cf, oldLabel)) count++;
    if (count === 0) {
        showNotice('#labelNotice', 'No box named "' + oldLabel + '" on ' + range.text + '.', true);
        return;
    }

    var newLabel = prompt('Rename "' + oldLabel + '" on ' + range.text + ' to:', oldLabel);
    if (newLabel === null) return; // Cancelled
    newLabel = newLabel.trim();
    if (!newLabel || newLabel === oldLabel) return;

    // Renaming into a name that is already in use merges the two; no dialog
    // (Ctrl+Z undoes), but the notice below says so in orange.
    var merged = getUsedLabels().indexOf(newLabel) !== -1;
    var newColor = stringToColor(newLabel);
    var skippedFrames = [];
    var renamed = [];
    for (var frame_nr in g_boxes) {
        if (!inRange(frame_nr)) continue;
        var boxesInFrame = g_boxes[frame_nr];
        var targetExists = labelExistsInFrame(frame_nr, newLabel);
        for (var k = 0; k < boxesInFrame.length; k++) {
            if (boxesInFrame[k].label !== oldLabel) continue;
            if (targetExists) {
                skippedFrames.push(frame_nr);
                continue;
            }
            renamed.push({box: boxesInFrame[k], label: oldLabel, color: boxesInFrame[k].color});
            boxesInFrame[k].label = newLabel;
            boxesInFrame[k].color = newColor;
        }
    }

    if (renamed.length > 0) {
        g_undoStack.push({type: 'custom', undo: function() {
            for (var u = 0; u < renamed.length; u++) {
                renamed[u].box.label = renamed[u].label;
                renamed[u].box.color = renamed[u].color;
            }
            refreshSuggestionNames();
        }});
        g_annotationHasChanged = true;
    }
    rebuildLabelDropdown();
    if (renamed.length > 0) {
        select.value = newLabel;
        $('#boxLabel').val(newLabel);
    }
    refreshSuggestionNames();
    redrawSequence();

    showNotice('#labelNotice', 'Renamed ' + renamed.length + ' box(es) "' + oldLabel + '" → "' +
        newLabel + '" on ' + range.text + '.' + (renamed.length ? ' Ctrl+Z undoes.' : '') +
        (skippedFrames.length ? ' Not on frame(s) ' + skippedFrames.join(', ') +
            ': they already have a "' + newLabel + '" box, so those stay "' + oldLabel + '".' : '') +
        (merged && renamed.length ? ' Note: "' + newLabel + '" was already used on other boxes;' +
            ' they now share the name.' : ''),
        skippedFrames.length > 0 || (merged && renamed.length > 0));
}

// Fills the Rename label / Delete boxes frame range for a label: from `frame` (or the label's
// first frame, if `frame` has no box with it) to the end of that section.
function setDeleteRange(label, frame) {
    var from = null;
    if (labelExistsInFrame(frame, label)) {
        from = frame;
    } else {
        for (var key in g_boxes) {
            var f = parseInt(key, 10);
            if (labelExistsInFrame(key, label) && (from === null || f < from)) from = f;
        }
    }
    if (from === null) {
        $('#labelFromFrame, #labelToFrame').val('');
        return;
    }
    var section = labelSectionFrom(label, from);
    $('#labelFromFrame').val(from);
    $('#labelToFrame').val(section[section.length - 1]);
}

// Sets the From/To range to the whole video: the loaded frames
// (g_sequenceLength is end - start with an inclusive end), widened to any
// frame that has boxes.
function setWholeVideoRange() {
    var from = g_startFrame, to = g_startFrame + g_sequenceLength;
    for (var key in g_boxes) {
        if (!g_boxes[key].length) continue;
        var f = parseInt(key, 10);
        if (f < from) from = f;
        if (f > to) to = f;
    }
    $('#labelFromFrame').val(from);
    $('#labelToFrame').val(to);
}

// Clicking a box shows its name in Used labels and fills the From/To
// range with its section from the current frame.
function showBoxLabel(box) {
    if (!box || !box.label) return;
    var select = document.getElementById('usedLabelsSelect');
    if (!select) return;
    select.value = box.label;
    setDeleteRange(box.label, g_currentFrameNr);
}

// Deletes the boxes with the label selected in Used labels on the frames in
// the From/To range (both included). One Ctrl+Z restores all of them.
function deleteSelectedLabel() {
    var select = document.getElementById('usedLabelsSelect');
    if (!select) return;
    var label = select.value;
    if (!label) {
        alert('Select the label of the boxes to delete, or click one of the boxes.');
        return;
    }
    var r = labelFrameRange();
    if (!r) return;
    var from = r.from, to = r.to;

    var removed = [], keyFrames = [];
    for (var fr in g_boxes) {
        var n = parseInt(fr, 10);
        if (n < from || n > to) continue;
        var boxes = g_boxes[fr], before = boxes.length;
        for (var i = 0; i < boxes.length; ) {
            if (boxes[i].label === label)
                removed.push({frame_nr: n, index: i, box: boxes.splice(i, 1)[0]});
            else
                i++;
        }
        if (before > 0 && dropKeyFrameIfEmpty(n))
            keyFrames.push(n);
    }
    var range = r.text;
    if (removed.length === 0) {
        showNotice('#labelNotice', 'No box named "' + label + '" on ' + range + '.', true);
        return;
    }
    g_undoStack.push({type: 'removeMany', removed: removed, keyFrames: keyFrames});
    g_annotationHasChanged = true;
    refreshSuggestionNames();
    rebuildLabelDropdown();
    redrawSequence();
    showNotice('#labelNotice', 'Deleted ' + removed.length + ' box(es) named "' + label + '" on ' +
        range + '. Ctrl+Z undoes.');
}

// After boxes change (deleted, drawn, moved, renamed, restored): suggestions
// under a box are hidden and those whose box is gone come back, and nested
// suggestions follow their parent's current name (proposals.js).
function refreshSuggestionNames() {
    if (!suggestionsLoaded()) return;
    syncCoveredProposals();
    refreshChildNames();
}

// proposals.js may fail to load (e.g. a missing file after an update); the box
// tool keeps working without suggestions.
function suggestionsLoaded() {
    return typeof drawProposals === 'function' && typeof syncCoveredProposals === 'function';
}

// Shows a short message that fades out by itself, so nothing has to be
// clicked away. Important messages are orange and stay longer.
var g_noticeTimers = {};
function showNotice(selector, text, important) {
    var el = $(selector);
    clearTimeout(g_noticeTimers[selector]);
    el.stop(true, true).text(text).css('color', important ? '#ffb040' : '').show();
    g_noticeTimers[selector] = setTimeout(function() { el.fadeOut(600); },
                                          important ? 10000 : 4000);
}

// One undo step per move/resize drag (only if the box actually changed).
function recordDragUndo() {
    var s = g_dragStart;
    g_dragStart = null;
    if (!s) return;
    var b = s.box;
    if (b.x === s.x && b.y === s.y && b.width === s.width && b.height === s.height) return;
    g_annotationHasChanged = true;      // else leaving the image would not ask to save
    // An adjusted box replaces the same-named box when copied to the next or
    // previous frame (copyBoxesToFrame), e.g. where an accepted track jumped
    // to another opening. A box that was never touched does not.
    var wasAdjusted = b.adjusted, wasChanged = b.changed;
    b.adjusted = b.changed = ++g_adjustCounter;
    g_undoStack.push({type: 'custom', undo: function() {
        b.x = s.x; b.y = s.y; b.width = s.width; b.height = s.height;
        b.adjusted = wasAdjusted;
        b.changed = wasChanged;
    }});
    refreshSuggestionNames();
    redrawSequence();
}

function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(v, hi));
}

function moveBox(boxNr, xDiff, yDiff) {
    var box = g_boxes[g_currentFrameNr][boxNr];
    box.x = clamp(box.x + xDiff, 0, g_canvasWidth - box.width);
    box.y = clamp(box.y + yDiff, 0, g_canvasHeight - box.height);
    redrawSequence();
}

function resizeBox(boxNr, xDiff, yDiff) {
    var box = g_boxes[g_currentFrameNr][boxNr];
    if (box.width > -xDiff + g_minimumSize)
        box.width = clamp(box.width + xDiff, g_minimumSize, g_canvasWidth - box.x);
    if (box.height > -yDiff + g_minimumSize)
        box.height = clamp(box.height + yDiff, g_minimumSize, g_canvasHeight - box.y);
    redrawSequence();
}

function createBox(x, y, x2, y2, label, color) {
    x = clamp(x, 0, g_canvasWidth);
    y = clamp(y, 0, g_canvasHeight);
    x2 = clamp(x2, 0, g_canvasWidth);
    y2 = clamp(y2, 0, g_canvasHeight);
    var originX = Math.min(x, x2);
    var originY = Math.min(y, y2);
    return {
        x: originX,
        y: originY,
        width: Math.max(x, x2) - originX,
        height: Math.max(y, y2) - originY,
        label: label,
        color: color
    };
}

// Returns the new box, or null if it was not added (too small, or the label is
// already used on that frame).
function addBox(frame_nr, x, y, x2, y2, label, color, recordUndo, updateDropdown, redraw) {
    if (recordUndo === undefined) recordUndo = true;
    if (updateDropdown === undefined) updateDropdown = true;
    if (redraw === undefined) redraw = true;
    // >=: resizeBox lets a box shrink to exactly g_minimumSize, and copying
    // such a box must not drop it
    if (Math.abs(x2 - x) >= g_minimumSize && Math.abs(y2 - y) >= g_minimumSize) {
        if (labelExistsInFrame(frame_nr, label)) return null;
        if (!color) color = stringToColor(label);
        else if (label && !g_labelColorMap[label]) g_labelColorMap[label] = color;
        var box = createBox(x, y, x2, y2, label, color);
        if (!(frame_nr in g_boxes))
            g_boxes[frame_nr] = [];
        g_boxes[frame_nr].push(box);
        // Boxes hydrated from the server on page load are not undoable user
        // actions - recording them here would let Ctrl+Z silently delete
        // already-saved boxes instead of just the most recent new one.
        var newKeyFrame = g_targetFrames.indexOf(frame_nr) === -1;
        if (recordUndo)
            g_undoStack.push({type: 'add', frame_nr: frame_nr, box: box, newKeyFrame: newKeyFrame});
        addKeyFrame(frame_nr);
        if (redraw)
            redrawSequence();
        // rebuildLabelDropdown() rescans every box on every frame; callers that
        // add many boxes in a loop (hydration, copy/paste) pass false and rebuild
        // once after the loop instead, to avoid an O(n^2) stall.
        if (updateDropdown)
            rebuildLabelDropdown();
        return box;
    }
    return null;
}

function labelExistsInFrame(frame_nr, label) {
    if (!(frame_nr in g_boxes)) return false;
    for (var i = 0; i < g_boxes[frame_nr].length; i++) {
        if (g_boxes[frame_nr][i].label === label) return true;
    }
    return false;
}

function redraw() {
    // Draw in-progress box (only if label not already used in this frame)
    if (g_paint && getCurrentLabel() && !labelExistsInFrame(g_currentFrameNr, getCurrentLabel())) {
        var previewColor = stringToColor(getCurrentLabel());
        var preview = createBox(g_BBx, g_BBy, g_BBx2, g_BBy2, '', previewColor);
        g_context.beginPath();
        g_context.lineWidth = 2;
        g_context.strokeStyle = previewColor;
        g_context.rect(preview.x, preview.y, preview.width, preview.height);
        g_context.stroke();
    }

    if (suggestionsLoaded())
        drawProposals();

    if (!(g_currentFrameNr in g_boxes)) return;

    for (var i = 0; i < g_boxes[g_currentFrameNr].length; ++i) {
        var box = g_boxes[g_currentFrameNr][i];
        g_context.beginPath();
        g_context.lineWidth = 2;
        g_context.strokeStyle = box.color;
        g_context.rect(box.x, box.y, box.width, box.height);
        // Resize corner indicator
        g_context.moveTo(box.x + box.width - g_cornerSize, box.y + box.height);
        g_context.lineTo(box.x + box.width, box.y + box.height - g_cornerSize);
        g_context.stroke();
        // Label text
        if (box.label) {
            g_context.font = 'bold 13px sans-serif';
            g_context.fillStyle = box.color;
            g_context.fillText(box.label, box.x + 4, box.y + 16);
        }
    }
}

function redrawSequence() {
    var index = g_currentFrameNr - g_startFrame;
    g_context.drawImage(g_sequence[index], 0, 0, g_canvasWidth, g_canvasHeight);
    redraw();
    var label = String(g_currentFrameNr) in g_subsequenceLabels
        ? g_subsequenceLabels[String(g_currentFrameNr)] : 'N/A';
    $('#subsequenceLabel').text(label);
}

// goToFrame() (annotationweb.js) clamps to g_framesLoaded-1, i.e. how many of this
// sequence's frame images have *finished downloading so far* - not a sequence
// boundary. On a "show_entire_sequence" task with ~1800 frames, that count lags
// well behind the real position for a while after page load, so goToFrame() would
// silently land on whatever frame happened to be loaded instead of the one we just
// copied to. Navigate directly to the real target frame instead, redrawing once its
// image has actually finished loading if it hasn't yet.
function goToCopiedFrame(frameNr) {
    setPlayButton(false);
    g_currentFrameNr = frameNr;
    $('#slider').slider('value', frameNr);
    $('#currentFrame').text(g_currentFrameNr);
    var marker_index = g_targetFrames.findIndex(index => index === frameNr);
    if (marker_index) {
        g_currentTargetFrameIndex = g_currentFrameNr;
    } else {
        g_currentTargetFrameIndex = -1;
    }

    var img = g_sequence[frameNr - g_startFrame];
    if (img && img.complete && img.naturalWidth > 0) {
        redrawSequence();
    } else if (img) {
        img.addEventListener('load', function onLoaded() {
            img.removeEventListener('load', onLoaded);
            if (g_currentFrameNr === frameNr) redrawSequence();
        });
    }
}

// Adds a copy of each given box to targetFrameNr, preserving label/color, and
// rebuilds the label dropdown once at the end. Shared by copyToNext/
// copyToPrevious/pasteAllBoxes so a future per-box field only needs to be
// threaded through in one place instead of three.
// A box with the same name already on the target frame is kept, unless
// replaceAdjusted is set and the copied box was drawn, moved or resized by
// hand (box.adjusted) more recently than the target box was changed by hand
// or accepted from a suggestion (box.changed): then the target box
// takes its position and size and its adjusted mark, so copying on carries
// the correction through the rest of an accepted series (e.g. where its track
// jumped to a smaller opening), while a box drawn or corrected by hand after
// that is kept. The whole copy is one Ctrl+Z step.
// Returns {replaced: [names], kept: [names of adjusted boxes kept as newer]}.
function copyBoxesToFrame(boxes, targetFrameNr, replaceAdjusted) {
    var replaced = [], kept = [], added = [], changed = [];
    var newKeyFrame = g_targetFrames.indexOf(targetFrameNr) === -1;
    for (var i = 0; i < boxes.length; i++) {
        var b = boxes[i];
        var old = replaceAdjusted && b.adjusted ? boxWithLabel(targetFrameNr, b.label) : null;
        if (old) {
            if ((old.changed || 0) >= b.adjusted) {
                // equal: both come from the same copy, neither is newer
                if ((old.changed || 0) > b.adjusted &&
                        (old.x !== b.x || old.y !== b.y || old.width !== b.width || old.height !== b.height))
                    kept.push(b.label);
                continue;
            }
            changed.push({box: old, x: old.x, y: old.y, width: old.width, height: old.height,
                          adjusted: old.adjusted, changed: old.changed});
            if (old.x !== b.x || old.y !== b.y || old.width !== b.width || old.height !== b.height)
                replaced.push(b.label);
            old.x = b.x; old.y = b.y; old.width = b.width; old.height = b.height;
            old.adjusted = old.changed = b.adjusted;
            continue;
        }
        var copy = addBox(
            targetFrameNr,
            b.x, b.y,
            b.x + b.width,
            b.y + b.height,
            b.label,
            b.color,  // preserve color
            false, false, false
        );
        if (copy) {
            added.push(copy);
            if (replaceAdjusted && b.adjusted)
                copy.adjusted = copy.changed = b.adjusted;
        }
    }
    if (added.length || changed.length) {
        g_undoStack.push({type: 'custom', undo: function() {
            var list = g_boxes[targetFrameNr] || [];
            added.forEach(function(box) {
                var at = list.indexOf(box);
                if (at !== -1) list.splice(at, 1);
            });
            changed.forEach(function(c) {
                c.box.x = c.x; c.box.y = c.y; c.box.width = c.width; c.box.height = c.height;
                c.box.adjusted = c.adjusted;
                c.box.changed = c.changed;
            });
            if (newKeyFrame)            // the copy made it a key frame: undo that too
                dropKeyFrameIfEmpty(targetFrameNr);
        }});
    }
    rebuildLabelDropdown();
    refreshSuggestionNames();
    redrawSequence();
    return {replaced: replaced, kept: kept};
}

function boxWithLabel(frame_nr, label) {
    var boxes = g_boxes[frame_nr] || [];
    for (var i = 0; i < boxes.length; i++)
        if (boxes[i].label === label) return boxes[i];
    return null;
}

function noticeReplaced(result, frameNr) {
    var parts = [];
    if (result.replaced.length)
        parts.push('Replaced "' + result.replaced.join('", "') + '" on frame ' + frameNr +
                   ' with the adjusted box. Ctrl+Z undoes.');
    if (result.kept.length)
        parts.push('Kept "' + result.kept.join('", "') + '" on frame ' + frameNr +
                   ': adjusted there more recently.');
    if (parts.length)
        showNotice('#copyNotice', parts.join(' '), result.kept.length > 0);
}

function copyToNext() {
    if (g_currentFrameNr < g_startFrame + g_sequenceLength) {
        var boxes_to_copy = g_boxes[g_currentFrameNr];
        if (!boxes_to_copy || boxes_to_copy.length === 0) return;
        var nextFrameNr = g_currentFrameNr + 1;
        var result = copyBoxesToFrame(boxes_to_copy, nextFrameNr, true);
        g_annotationHasChanged = true;
        goToCopiedFrame(nextFrameNr);
        noticeReplaced(result, nextFrameNr);
    }
}

function copyToPrevious() {
    if (g_currentFrameNr > g_startFrame) {
        var boxes_to_copy = g_boxes[g_currentFrameNr];
        if (!boxes_to_copy || boxes_to_copy.length === 0) return;
        var previousFrameNr = g_currentFrameNr - 1;
        var result = copyBoxesToFrame(boxes_to_copy, previousFrameNr, true);
        g_annotationHasChanged = true;
        goToCopiedFrame(previousFrameNr);
        noticeReplaced(result, previousFrameNr);
    }
}

function updateBoxClipboardStatus() {
    var el = document.getElementById('boxClipboardStatus');
    if (!el) return;
    el.textContent = g_boxClipboard.length > 0
        ? 'Clipboard: ' + g_boxClipboard.length + ' box' + (g_boxClipboard.length === 1 ? '' : 'es')
        : 'Clipboard: empty';
}

// Copies every box on the current frame into a clipboard that survives jumping
// to a non-adjacent frame (unlike copyToNext/copyToPrevious), for the case where
// the same set of boxes needs to reappear several frames later.
function copyAllBoxes() {
    var boxes = g_boxes[g_currentFrameNr];
    if (!boxes || boxes.length === 0) {
        alert('No boxes on the current frame to copy.');
        return;
    }
    g_boxClipboard = boxes.map(function(b) {
        return { x: b.x, y: b.y, width: b.width, height: b.height, label: b.label, color: b.color };
    });
    updateBoxClipboardStatus();
}

function pasteAllBoxes() {
    if (!g_boxClipboard || g_boxClipboard.length === 0) {
        alert("Clipboard is empty. Use 'Copy all boxes' first.");
        return;
    }
    copyBoxesToFrame(g_boxClipboard, g_currentFrameNr);
    g_annotationHasChanged = true;
}

function loadBBTask(image_sequence_id) {
    g_backgroundImage = new Image();
    g_backgroundImage.src = '/show_frame/' + image_sequence_id + '/' + 0 + '/' + g_taskID + '/';
    g_backgroundImage.onload = function() {
        g_canvasWidth = this.width;
        g_canvasHeight = this.height;

        // Hydrate saved boxes now that the real canvas size is known. Doing this
        // earlier (e.g. synchronously at page load) would clamp coordinates against
        // the 512x512 default in createBox(), collapsing/mispositioning any box
        // outside that range.
        for (var i = 0; i < g_hydrationBoxes.length; i++) {
            var b = g_hydrationBoxes[i];
            try {
                addBox(b.frame_nr, b.x, b.y, b.x + b.width, b.y + b.height, b.label, undefined, false, false, false);
            } catch (e) {}
        }
        g_hydrationBoxes = [];
        rebuildLabelDropdown();

        // Snap to the first key frame before setting up mouse handlers.
        // loadSequence sets g_currentFrameNr=0 because g_targetFrames is empty
        // at that point in its code; addKeyFrame runs later, so we correct it here.
        if (g_targetFrames.length > 0) {
            g_currentFrameNr = g_targetFrames[0];
            $('#slider').slider('value', g_currentFrameNr);
            $('#currentFrame').text(g_currentFrameNr);
        }
        setupSegmentation();
    };
}

// Boxes accepted from a suggestion carry in-memory links (src, acceptGroup,
// coveredSrc; acceptGroup even points back to the box). They are not saved.
function boxSaveFields(key, value) {
    return key === 'src' || key === 'acceptGroup' || key === 'coveredSrc' ? undefined : value;
}

function sendDataForSave() {
    // Also reached from the "Save and go to next/previous" dialog, so not only
    // the (disabled) Save button: see saveBlockedByLoading in proposals.js.
    if (typeof saveBlockedByLoading === 'function' && saveBlockedByLoading()) {
        g_returnURL = '';       // a later Save stays on this video
        return $.Deferred().resolve({success: 'false', message:
            'Wait until the box suggestions have loaded, then save. While they load, ' +
            'tracks you accepted are still being continued on the new frames.'}).promise();
    }
    return $.ajax({
        type: 'POST',
        url: '/bronchoscopy-bounding-box/save/',
        data: {
            image_id: g_imageID,
            boxes: JSON.stringify(g_boxes, boxSaveFields),
            task_id: g_taskID,
            target_frames: JSON.stringify(g_targetFrames),
            quality: $('input[name=quality]:checked').val(),
            rejected: g_rejected ? 'true' : 'false',
            comments: $('#comments').val(),
        },
        dataType: 'json'
    });
}
