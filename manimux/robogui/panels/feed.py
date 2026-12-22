"""Shared Viser slots and independent scrolling for text panels."""

from typing import Any

_KEEP = 200

# Allocate a full history on first use. Adding siblings can rebuild the DOM
# and interrupt text selection, scrolling or an open image.
# Viser inserts this HTML with innerHTML: <script> does not run, but inline handlers do,
# and an <img> with an empty data URL fires onerror once inserted. Inline handlers
# resolve bare names on the element first, so window is named explicitly.
_SCROLLER = "var c=this;while(c&&getComputedStyle(c).overflowY!='auto')c=c.parentElement;"
# Header: follow new lines only while the view is at the bottom.
_BIND = _SCROLLER + (
    "if(c&&!c.__mxBound){c.__mxBound=1;c.__mxPinned=true;"
    "function follow(){if(c.__mxPinned)c.scrollTop=c.scrollHeight;}"
    "window.requestAnimationFrame(follow);"
    "c.addEventListener('load',function(e){"
    "if(e.target.matches('.mx-harness-step figure > img'))follow();},true);"
    "c.addEventListener('scroll',"
    "function(){c.__mxPinned=c.scrollTop+c.clientHeight>=c.scrollHeight-8;});}"
)
_FOLLOW = _SCROLLER + "if(c&&c.__mxPinned!==false)c.scrollTop=c.scrollHeight;"
# The camera column scrolls when the operator expands the feed past the viewport.
_RESIZE = (
    "(function(e){e.preventDefault();var w=window,c=e.currentTarget;"
    "while(c&&getComputedStyle(c).overflowY!='auto')c=c.parentElement;if(!c)return;"
    "var y0=e.clientY,h0=c.getBoundingClientRect().height;"
    "function mv(v){var h=Math.max(80,Math.min(w.innerHeight*0.85,h0+y0-v.clientY));"
    "document.documentElement.style.setProperty('--manimux-agent-feed-height',h+'px');}"
    "function up(){w.removeEventListener('mousemove',mv);w.removeEventListener('mouseup',up);}"
    "w.addEventListener('mousemove',mv);w.addEventListener('mouseup',up);})(event)"
)
_RUN = '<img alt="" src="data:," style="display:none" onerror="{}">'


class FeedPanel:
    """Keep stable Viser elements for independently scrolling histories."""

    def __init__(self, gui: Any) -> None:
        self._gui = gui
        self._slots: list[Any] = []
        self.container = gui.add_folder("", visible=False)
        with self.container:
            self.header = gui.add_html("")

    def _ensure_slots(self) -> None:
        if not self._slots:
            with self.container:
                self._slots = [self._gui.add_html("") for _ in range(_KEEP)]

    def set_visible(self, visible: bool) -> None:
        if visible:
            self._ensure_slots()
        self.container.visible = visible
