/* Loaded only for the active Amane session. Match exact session window titles. */
const windows = { avatar: null, fallback: null, chat: null };
const gap = 12;
let arranging = false;
let anchor = null;

function clamp(value, min, max) {
    return Math.max(min, Math.min(value, Math.max(min, max)));
}

function move(window, x, y) {
    const box = window.frameGeometry;
    if (box.x === x && box.y === y)
        return;
    window.frameGeometry = { x: x, y: y, width: box.width, height: box.height };
}

function arrange() {
    const avatar = windows.avatar || windows.fallback;
    const chat = windows.chat;
    if (!avatar || arranging || avatar.move || avatar.resize)
        return;
    arranging = true;
    try {
        const area = workspace.clientArea(KWin.MaximizeArea, avatar);
        const a = avatar.frameGeometry;
        const c = chat ? chat.frameGeometry : null;
        let x = anchor ? a.x : area.x + area.width - a.width - gap;
        let y = anchor ? a.y : area.y + area.height - a.height - gap;
        if (anchor && anchor !== avatar) {
            x = anchor.frameGeometry.x;
            y = anchor.frameGeometry.y;
        }
        x = clamp(x, area.x, area.x + area.width - a.width);
        y = clamp(y, area.y, area.y + area.height - a.height);
        if (c) {
            if (a.width + c.width + gap <= area.width) {
                const left = x - c.width - gap;
                const right = x + a.width + gap;
                const roomOnLeft = x - area.x;
                const roomOnRight = area.x + area.width - right + gap;
                const preferLeft = left >= area.x ||
                    (right + c.width > area.x + area.width && roomOnLeft >= roomOnRight);
                if (preferLeft)
                    x = Math.max(x, area.x + c.width + gap);
                else
                    x = Math.min(x, area.x + area.width - a.width - c.width - gap);
                move(chat, preferLeft ? x - c.width - gap : x + a.width + gap,
                     clamp(y, area.y, area.y + area.height - c.height));
            } else if (a.height + c.height + gap <= area.height) {
                const above = y - c.height - gap >= area.y ||
                    y + a.height + gap + c.height > area.y + area.height;
                y = above ? Math.max(y, area.y + c.height + gap) :
                    Math.min(y, area.y + area.height - a.height - c.height - gap);
                move(chat, clamp(x, area.x, area.x + area.width - c.width),
                     above ? y - c.height - gap : y + a.height + gap);
            }
        }
        move(avatar, x, y);
        anchor = avatar;
        if (trace) {
            const location = w => w ? [w.frameGeometry.x, w.frameGeometry.y,
                                       w.frameGeometry.width, w.frameGeometry.height] : null;
            print("Amane placement " + JSON.stringify({avatar: location(avatar), chat: location(chat)}));
        }
    } finally {
        arranging = false;
    }
}

function track(window) {
    for (const role of Object.keys(titles)) {
        const matches = window.caption === titles[role] ||
            window.caption === titles[role] + " — Amane (天音) Desktop Companion";
        if (!matches || windows[role] === window)
            continue;
        windows[role] = window;
        window.frameGeometryChanged.connect(arrange);
        window.interactiveMoveResizeFinished.connect(arrange);
        arrange();
    }
}

function watch(window) {
    window.captionChanged.connect(() => track(window));
    track(window);
}

workspace.windowAdded.connect(watch);
workspace.windowRemoved.connect(window => {
    for (const role of Object.keys(windows)) {
        if (windows[role] === window)
            windows[role] = null;
    }
    if (anchor === window)
        anchor = null;
    arrange();
});
workspace.screensChanged.connect(arrange);
for (const window of workspace.windowList())
    watch(window);
