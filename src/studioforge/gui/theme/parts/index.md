# The parts of CoreForge

An app names the ones it uses under `parts` in its `forgeui.json`; what a part needs comes along.

| Part | Use it for | Needs |
|---|---|---|
| core | themes, buttons, fields, lists, dialogs, menus, toasts, settings |  |
| themes | choosing a theme from small live pictures, matching the system, trying one on | core |
| comfort | settings for text size, line spacing, font, density, contrast and motion, on every page before it is drawn | core |
| colour | a theme from one colour that people make for themselves, kept on the device; a card for it in the part themes | core |
| pages | views and pages that slide or fade into each other, a row that grows into its page | core |
| layers | the phone's Back button, dragging and swiping for your own panels | core |
| windows | windows people keep open, docked beside the page or minimised to pills | layers |
| viewer | any file full screen: pictures and video with swipe and zoom, sound, PDF, your own views, a card for the rest | layers |
| gallery | a grid of pictures, videos and files: loads as you scroll, opens in the viewer, choosing several, days, a strip | layers, viewer |
| compare | two pictures or videos against each other: a divider, side by side, see-through, by turns, what differs | layers, viewer |
| crop | cut, turn, straighten and flip a picture, light and colours, a painted mask; a file field that crops | layers |
| menus | menus from a list, right-click menus, search and pick, a command palette, shortcuts | core |
| panes | a divider between two panes, dialogs and panels people can resize | layers |
| lock | a PIN or password page, locking after a time of quiet | core |
| lists | lists put in order by dragging, tables that sort and filter | layers |
| select | a drop-down with search, pictures, several at once, free text, choices from a server | layers |
| dates | days, times, months and weeks in fields one can type in, a span of two days, a calendar, the hours of a week | layers |
| tables | tables with search, filters, columns to move and resize, rows to choose, open and edit, groups, totals, any number of rows | layers, lists, menus, select, dates |
| lanes | columns of cards that go from one to the next, as on a kanban board: drag, add, fold, undo | layers, menus, lists |
| charts | bars, lines, small trend lines, gauges, rings and maps of heat, from numbers or from a table | core |
| numbers | rows of numbers to set: a slider and a field each, back to the default, a mark on what changed, groups that fold, presets | core |
| trace | a small graph of values while they change: one to four curves over time, a line for now, a band to reach | charts |
| timeline | rows of events over time to drag, resize, copy and delete, with a playhead to scrub, a loop range and zoom; the app plays | layers |
| picker | a bar of characters, voices, models or accounts to choose from | layers, menus, lists |
| files | files dropped, pasted or chosen, with small pictures, progress and retry | core |
| composer | the box a message is written in: grows, files, quotes, drafts for each chat, menus on / and @, Send and Stop | layers, menus, files |
| voice | a microphone button: hold or press, a moving line, a pause ends it, and the words go into the field; the recogniser is yours | menus |
| diff | what changed between two texts or in a patch: one column or side by side, words marked, the rest folded | menus |
| approvals | what an agent wants to do, for a person to allow once, always or not, with the command or the change it is about | core |
| reactions | the row of emoji under a message: counts, who it was, a quick chooser and all the others | layers, menus, lists, picker |
| maths | formulas in TeX, in messages by itself and anywhere on a page; an add-on to markdown | core |
| live | a log that follows, jobs with progress, a lost connection | core |
| update | "a new version is ready, reload" in an open tab, and the service worker registered | core |
| waits | what to show while something takes time: thinking, drafting, loading, queued | core |
| thinking | a model's reasoning told apart from its answer, whatever marks it uses, and the box it is shown in | core |
| markdown | the text of a message: Markdown, role play or your own rules, drawn steadily while it arrives | thinking |
| chat | a conversation with a model: growing replies, tools, versions, following the end | waits |
| forms | a field for a secret, a form in steps | core |
| board | a surface to arrange things on: drag, resize, line up, undo | layers, menus |
| frames | a frame editor on a picture: panels, crops, regions | menus |
| regions | paint the regions of a picture with a brush, and place points and lines on it; each region a small grey picture | viewer |
| stage | a character in a circle that listens, thinks and talks, from a picture or a rig | core |
| rigs | two ready characters for the stage: a person and a pixel frog | stage |
| animals | eleven more characters for the stage: owl, penguin, tortoise, bee, bat, octopus, lobster, duck, cat, dog, robot | stage |
| faces | eleven characters made from pictures: people in photos, drawings, pets, a robot, a monster | stage |
| scenes | backgrounds and overlays for the stage: meadow, night, under water, room, code; rain, snow, confetti, thinking, asleep | stage |
| motion | a movement for any character made with sliders and a time line, no code | layers, stage |
| lips | mouth shapes read from the voice itself, for speech without word timings | stage |
| hearing | mouth shapes heard in a voice by a small network, for a clip without times or a live voice | stage |
| maker | make such a character from any picture: a photo, a drawing, an animal | stage |
| painter | ask an image service for a picture: OpenAI's shape, MiniMax, a workflow server, or your own address | core |
| talk | characters that say a script, alone or in conversation, saved as a video | stage |
| finder | find the face in a picture, in the browser: eyes, brows, mouth, chin, and what is background | core |

**Packs** are parts that go together: name one under `packs` and its parts come along with those under `parts`.

| Pack | For | Parts |
|---|---|---|
| chat | an app people talk with: replies, the message box, speaking instead of typing, questions to allow a tool, waiting lines, menus, files in and out, full screen | chat, composer, voice, approvals, diff, markdown, waits, menus, viewer, files |
| files | an app full of files: drop, sort, a grid of pictures, look at anything | gallery, compare, crop, viewer, files, lists |
| data | tables, charts, drop-downs, dates, logs, jobs and boards of cards side by side | tables, select, dates, live, panes, charts, lanes |
| characters | characters that talk, and making one from any picture | stage, faces, rigs, animals, scenes, talk, maker, finder, painter, files |
| editor | a screen for tuning and editing: rows of numbers with a live graph, regions painted on a picture, events on a time line | numbers, trace, regions, timeline |
| look | how the app looks, reads and moves: themes, text, motion, pages that slide | themes, colour, comfort, pages |

**Core in pieces:** `ui-components.js` comes whole unless `core` names the pieces an app uses, `[]` for the base alone (icons, words, closing dialogs, keys in toolbars). What a part needs comes along by itself.

| Piece | Gives |
|---|---|
| dialogs | confirm(), alert() and prompt(), and a press beside a dialog that closes it |
| toasts | toast(), dismissToast(), toastLog() |
| copy | copy() and copy buttons |
| fields | validate(), and text fields that grow |
| settings | setting(), settingState(), settingsPage(), saveBar() |
| menus | menus and popovers that open beside their button, and their keys |
| emoji | emojify(): emoji drawn as icons |
| times | timeAgo(), duration(), and <time data-ui-ago> that stays current |
| states | empty() and fault(): nothing here yet, that did not work |
