// Minimal full-screen terminal support with plain ANSI/VT sequences (no ncurses):
// alternate screen, hidden cursor, keyboard input without echo, window size, and frames drawn in
// one write (cursor home + lines + erase-to-end-of-line, inside a synchronized-update bracket)
// so that nothing flickers. The terminal is restored on leave(), at exit, and on fatal signals.
#pragma once
#include <string>
#include <vector>

namespace tui {

enum class Color { Default, Dim, Bold, Green, Yellow, Red, Cyan, Blue };

// One screen line made of styled segments; tracks the visible width (UTF-8 aware, escape codes
// not counted) and truncates at `max` columns.
class Line {
   public:
    explicit Line(int max) : max_(max) {}
    Line& add(const std::string& text, Color c = Color::Default);
    Line& pad_to(int col);   // spaces up to that column
    int width() const { return width_; }
    const std::string& str() const { return s_; }

   private:
    std::string s_;
    int width_ = 0, max_;
};

class Terminal {
   public:
    // out_fd: the terminal (a dup of the original stdout). Returns false if it is not a terminal.
    bool enter(int out_fd);
    void leave();
    bool active() const { return active_; }
    void size(int& cols, int& rows) const;
    // Draws `lines` (already at most `cols` wide) as the whole screen.
    void frame(const std::vector<std::string>& lines, int rows);
    // Waits up to timeout_ms for a key. Returns the character, or -1.
    int read_key(int timeout_ms);
    static bool utf8();     // the locale is UTF-8 (box drawing characters allowed)
    static bool color();    // NO_COLOR not set, TERM not "dumb"

   private:
    bool active_ = false, stdin_eof_ = false;
    int out_ = -1;
};

// Signals: SIGINT/SIGTERM/SIGHUP set quit_requested() (a second SIGINT while quitting restores the
// terminal and exits at once); SIGWINCH sets resized(). Fatal signals restore the terminal first.
void install_signal_handlers();
bool quit_requested();
void clear_quit();
bool take_resized();

}  // namespace tui
