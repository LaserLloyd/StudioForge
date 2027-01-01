/* GENERATED component helpers: CoreForge 3.0.0, drop-in bundle (ui-theme/).
   https://github.com/LaserLloyd/CoreForge . Do not edit this copy: update the whole
   folder (python ui-theme/update.py) and keep app styles in the app.
   body sha256: b12d8227ef45bcb4 */
/* ============================================================================
   ui-components.js — behaviour for the component layer (optional) · CoreForge
   ----------------------------------------------------------------------------
   Themed dialogs and toasts, a copy-to-clipboard helper, inline field
   validation, settings-row wiring, the icon helpers and a string table for all
   of them. Load it anywhere (defer is fine):

     <script src="ui-theme/ui-components.js" defer></script>

     if (await UIComponents.confirm({ title: 'Delete job?', message: 'This cannot be undone.',
                                      confirmLabel: 'Delete', danger: true })) { ... }
     await UIComponents.alert('Saved.');
     const name = await UIComponents.prompt({ title: 'Rename', value: 'draft-1' });  // null on cancel
     // dismissable: true on any of the three: a press outside the box cancels
     UIComponents.toast('Settings saved', { kind: 'success' });  // kind: info|success|warning|danger
     UIComponents.toast('Message deleted', { action: { label: 'Undo', onClick: restore } });
     UIComponents.toastLog();                               // every toast so far, newest last

     await UIComponents.copy(button);                       // copies .ui-copy / .ui-codeblock text
     UIComponents.validate(input, 'Enter a port from 1 to 65535.');   // aria-invalid + message
     UIComponents.validate(input, null);                    // clear it
     UIComponents.setting(row, { default: '8080' });        // "reset to default" for a .ui-setting
     UIComponents.settingState(row, 'saved');               // saving | saved | error, beside the control
     UIComponents.settingsPage(page);                       // a .ui-settings-page: sections and search (init() runs it)
     UIComponents.saveBar(bar, { watch: form, onSave: send }); // a .ui-savebar for fields saved together

     button.append(UIComponents.icon('trash'));             // <svg class="ui-icon"> from icons.svg
     UIComponents.iconFor('🗑️');                            // 'trash' (null when no icon means it)
     UIComponents.emojify(message, 'text');                 // emoji as icons | text colour | colour
     <div data-ui-emoji="icon">                             // the same, run by init()

     Wired by itself once loaded (no calls needed): menus (.ui-menu[popover]) take
     the keyboard and sit next to their button; tooltips hide on Esc; toolbars and
     tablists with data-ui-roving get arrow keys; .ui-search__clear empties its
     field; .ui-dialog__close and .ui-dialog__handle close their dialog (the handle
     also by dragging it down); .ui-textarea--auto and .ui-composer__input grow
     with their text where CSS cannot do it (UIComponents.autosize).

   Nothing here writes a style attribute or injects a <style>: positions are set
   through the CSSOM, so a page with a strict Content-Security-Policy (no
   'unsafe-inline' for styles) works.

   Icons come from icons.svg next to this file; data-icons="<url>" on the script tag
   points elsewhere. On another origin (a CDN) the sprite is fetched once and put in
   the page, because <use> cannot reach across origins.

   Every string is set as text, never as HTML, so it is safe to show user
   input. A string argument is shorthand for { message: string }.

   Words this file puts on the page (Cancel, OK, Copy, Copied, Reset to default, ...)
   come from a string table, so an app can translate them:

     UIComponents.setStrings({ cancel: 'キャンセル', ok: 'OK' });   // merge overrides
     await UIComponents.loadLocale('ja');          // fetches locales/ja.json next to this file
     <script src=".../ui-components.js" data-locale="ja">     // that language, whatever <html lang> says
     <script src=".../ui-components.js" data-locale="auto">   // <html lang>, also a language you added
     <script src=".../ui-components.js" data-locale="off">    // English until you load one
     <html data-ui-str-cancel="Annuler">           // any element: its subtree uses this word

   With no data-locale the words follow the page too: when <html lang> is one of the shipped
   languages, its file is loaded by itself, and again when lang changes. That stops as soon
   as the app calls loadLocale(), and words set with setStrings() are kept.

   Order of precedence for a word: a data-ui-str-<key> attribute on the element
   or an ancestor, then setStrings()/loadLocale(), then the English default.
   Placeholders like {name} are filled from the call. ui-theme/locales/ holds
   en.json (the defaults) and one file each for ar, de, es, fr, ja, pt and zh.
   ============================================================================ */
(function (global) {
  'use strict';
  // Loaded twice (two script tags, a bundler and a tag): keep the first copy, or every
  // document listener would run twice.
  if (global.UIComponents) return;

  var doc = global.document;
  var script = doc.currentScript;
  var base = script && script.src ? script.src.replace(/[^\/]*$/, '') : '';

  /* ---- Strings ---------------------------------------------------------- */

  // Keep in step with locales/en.json (the browser tests compare them).
  var DEFAULTS = {
    cancel: 'Cancel',
    ok: 'OK',
    confirm: 'Confirm',
    input: 'Input',
    message: 'Message',
    value: 'Value',
    copy: 'Copy',
    copied: 'Copied',
    copyFailed: 'Copy failed',
    reset: 'Reset to default',
    resetNamed: 'Reset {name} to default',
    basic: 'Basic',
    advanced: 'Advanced',
    setByEnv: 'Set by environment',
    close: 'Close',
    dismiss: 'Dismiss',
    clear: 'Clear',
    notifications: 'Notifications',
    code: 'Code',
    table: 'Table',
    theme: 'Theme',
    matchSystem: 'Match system',
    themesCore: 'Core',
    themesOptIn: 'Opt-in',
    back: 'Back',
    save: 'Save changes',
    discard: 'Discard changes',
    saving: 'Saving…',
    saved: 'Saved',
    notSaved: 'Not saved. Try again.',
    unsaved: 'Unsaved changes: {count}',
    settingsFound: 'Settings found: {count}',
    settingsNone: 'No setting matches “{query}”.',
    closeSettings: 'Close settings',
    timeNow: 'just now',
    faultTitle: 'That did not work',
    faultRetry: 'Try again',
    faultDetails: 'Details',
    // the windows part
    winMinimise: 'Minimise',
    winClose: 'Close {name}',
    winLayout: 'Window layout',
    winFloat: 'Float',
    winDockLeft: 'Dock left',
    winDockRight: 'Dock right',
    winFull: 'Full screen',
    winMove: '{name}. Drag to move. With the keyboard: arrows move it, Alt and arrows resize it, Enter fills the screen.',
    winRestore: 'Open {name}',
    winFinished: '{name} has something new',
    winPaused: 'Asleep',
    winAsleep: '{name} was put to sleep to save memory. Open it to reload it.',
    winRelease: 'Let go to close',
    winBusy: '{name} is still working on something. Close it anyway?',
    winUnsaved: '{name} has changes that are not saved. Close it anyway?',
    winCloseAnyway: 'Close',
    winKeepOpen: 'Keep it open',
    winNarrow: 'Not enough room to dock here. It fills the screen until the window is wider.',
    winDivider: 'Resize the docked window',
    winSwitcher: 'Minimised windows',
    // the viewer part
    viewerDialog: 'Viewer',
    viewerPrevious: 'Previous',
    viewerNext: 'Next',
    viewerZoomIn: 'Zoom in',
    viewerZoomOut: 'Zoom out',
    viewerZoomFit: 'Fit to screen',
    viewerOptions: 'Options',
    viewerHideOptions: 'Hide options',
    viewerToolbar: 'Tools',
    viewerDetails: 'Details',
    viewerPosition: '{n} of {total}',
    viewerDownload: 'Download',
    viewerOpenOriginal: 'Open original',
    viewerCopyImage: 'Copy image',
    viewerImageCopied: 'Image copied',
    viewerRetry: 'Retry',
    viewerLoadError: 'This picture could not be loaded.',
    viewerFile: 'File',
    viewerSize: 'Size',
    viewerCopyText: 'Copy text',
    viewerPicture: 'Picture',
    viewerPlay: 'Play video',
    viewerPlayError: 'This browser cannot play this file, or it did not load.',
    viewerShowError: 'This could not be shown.',
    viewerLoading: 'Loading',
    viewerOpen: 'Open',
    viewerPlaying: 'Playback',
    viewerStart: 'Play',
    viewerPause: 'Pause',
    viewerPlace: 'Position',
    viewerMute: 'Mute',
    viewerUnmute: 'Unmute',
    viewerVolume: 'Volume',
    viewerSpeed: 'Speed',
    viewerFull: 'Full screen',
    stageUnmute: 'Turn on sound',
    undo: 'Undo',
    redo: 'Redo',
    menu: 'Menu',
    recent: 'Recent',
    pickSearch: 'Search',
    pickNone: 'Nothing matches “{query}”.',
    commands: 'Commands',
    commandsHint: 'Type a command',
    shortcuts: 'Keyboard shortcuts',
    keysPress: 'Press the keys',
    keysNone: 'No shortcut',
    splitBar: 'Divider. Arrows move it, Enter folds a side.',
    resizeGrip: 'Resize. Arrows change the size.',
    lockTitle: 'Locked',
    lockUser: 'User name',
    lockPin: 'PIN',
    lockPassword: 'Password',
    lockOpen: 'Unlock',
    lockKeys: 'Number pad',
    lockDelete: 'Delete last digit',
    lockRemember: 'Remember this device',
    lockWait: 'Too many tries. Try again in {time}.',
    lockOffline: 'The server does not answer. Check the connection and try again.',
    lockWrongPin: 'Wrong PIN. Try again.',
    lockWrong: 'Wrong password. Try again.',
    sortMoved: '{name}: place {n} of {total}',
    sortOnto: '{name}, {n} of {total}. Arrows choose where to drop, Enter drops, Escape cancels',
    sortOntoAt: '{name}, {n} of {total}',
    sortDropped: 'Dropped onto {name}',
    sortKept: 'Not dropped',
    sortNoTarget: 'Nowhere to drop this',
    sortedUp: 'Sorted by {name}, lowest first',
    sortedDown: 'Sorted by {name}, highest first',
    tableFound: 'Rows found: {count}',
    // the tables part
    tableSearch: 'Search the table',
    tableFilter: 'Filter',
    tableView: 'View',
    tableColumns: 'Columns',
    tableSortBy: 'Sort by',
    tableGroupBy: 'Group by',
    tableNoGroups: 'No groups',
    tableRows: 'Height of the rows',
    tableCompact: 'Tight',
    tableComfortable: 'Normal',
    tableSpacious: 'Roomy',
    tableCopy: 'Copy the table',
    tableExport: 'Save as CSV',
    tableReset: 'Back to the first view',
    tableMenu: '{name}: sort, filter, move',
    tableUp: 'Lowest first',
    tableDown: 'Highest first',
    tableThen: 'Then by this',
    tableFilterThis: 'Filter this column',
    tableGroup: 'Group by this',
    tableEarlier: 'Move towards the start',
    tableLater: 'Move towards the end',
    tableFit: 'Fit the width',
    tableHide: 'Hide this column',
    tableMoved: '{name}: column {n} of {total}',
    tableContains: 'Contains',
    tableMin: 'At least',
    tableMax: 'At most',
    tableYes: 'Yes',
    tableNo: 'No',
    tableBlank: '(empty)',
    tableNoFilters: 'Take the filters away',
    tableNoMatch: 'No row fits',
    tableEmpty: 'Nothing here yet',
    tableCount: 'Rows: {count}',
    tableOf: '{n} of {total} rows',
    tableTotal: 'Total',
    tableAll: 'Choose all rows',
    tablePick: 'Choose {name}',
    tableMore: 'Details of {name}',
    // the select part
    selectChoose: 'Choose',
    selectCreate: 'Add “{text}”',
    selectRemove: 'Remove {name}',
    selectEmpty: 'There is nothing to choose from.',
    selectFailed: 'The choices could not be loaded.',
    selectFound: 'Choices: {count}',
    selectAll: 'All',
    selectNone: 'None',
    selectDone: 'Done',
    // the dates part
    dateFrom: 'From',
    dateTo: 'To',
    dateThen: 'Now choose the last day',
    dateOpen: 'Open the calendar',
    dateOpenTime: 'Choose a time',
    dateType: 'Type it',
    dateNotDay: 'This is not a date. Write it like {example}.',
    dateNotTime: 'This is not a time. Write it like {example}.',
    dateOff: 'This day cannot be chosen.',
    datePrevious: 'Earlier',
    dateNextPage: 'Later',
    dateFar: 'choose a month or a year',
    dateWeek: 'Week {n}, {year}',
    dateWeekShort: 'Week',
    dateLast: 'Last {n} days',
    dateNext: 'Next {n} days',
    dateTime: 'Time',
    dateHours: 'Hours',
    dateMinutes: 'Minutes',
    dateSeconds: 'Seconds',
    dateHalf: 'Before or after noon',
    weekLabel: 'Hours of the week',
    weekAdd: 'Add hours on {day}',
    weekEvery: 'Every day',
    weekWork: 'Weekdays',
    weekEnd: 'Weekend',
    weekAlsoAll: 'Also every day',
    weekAlsoWork: 'Also weekdays',
    weekRemove: 'Remove',
    weekNever: 'No hours chosen',
    weekAlways: 'Always',
    weekAllDay: 'all day',
    // the picker, files, live, forms, board and other parts
    pickerLabel: 'Choose',
    pickerSearch: 'Search all',
    pickerAdd: 'Add',
    filesDrop: 'Drop to add',
    filesBig: '{name} is larger than {size}.',
    filesMany: 'Files allowed at once: {count}',
    filesType: '{name} is not a kind of file that fits here.',
    filesNoPlace: '{name} cannot be added here.',
    filesFolder: 'Folders cannot be added. Choose the files inside.',
    filesFailed: '{name} could not be sent.',
    filesNotSent: 'Not sent',
    filesRetry: 'Send {name} again',
    filesRemove: 'Remove {name}',
    logLabel: 'Log',
    logFind: 'Filter lines',
    logLevel: 'Level',
    logAll: 'Everything',
    logInfo: 'Info and up',
    logWarnings: 'Warnings and errors',
    logErrors: 'Errors only',
    logNew: 'New lines: {count}',
    logEnd: 'Go to the end',
    jobDone: 'Done',
    jobFailed: 'Failed',
    jobCancelled: 'Cancelled',
    jobPaused: 'Paused',
    jobUnknown: 'Unknown',
    linkLost: 'Connection lost. Trying again.',
    linkOffline: 'You are offline.',
    linkNow: 'Try now',
    linkBack: 'Connected again.',
    secretShow: 'Show',
    stepsNext: 'Next',
    stepsFinish: 'Finish',
    stepsAt: 'Step {n} of {total}: {name}',
    boardLabel: 'Board',
    boardItem: 'item',
    boardPicked: '{count} selected',
    boardAdd: 'Add to the board',
    boardCopy: 'Duplicate',
    boardFront: 'Bring to front',
    boardBack: 'Send to back',
    boardLock: 'Lock in place',
    boardUnlock: 'Unlock',
    boardRemove: 'Remove',
    boardGone: 'Removed. Ctrl+Z brings it back.',
    framesLabel: 'Frame editor. Frames: {count}',
    framesTools: 'Frame tools',
    framesFrame: 'Frame {n}',
    framesSide: 'Side {n} of {total}',
    framesCorner: 'Corner {n} of {total}',
    framesNew: 'New frame',
    framesDraw: 'Draw a frame',
    framesDrawHelp: 'Click each corner, then the first one again. Or drag from corner to corner for a box.',
    framesLasso: 'Draw around',
    framesLassoHelp: 'Draw around the shape; it becomes a frame with few corners.',
    framesCut: 'Cut',
    framesCutHelp: 'Drag a line across a frame to split it in two.',
    framesCutMiss: 'The line did not cross a frame from side to side.',
    framesMerge: 'Merge',
    framesMergeHelp: 'Click the frame to join with this one.',
    framesApart: 'These frames do not face each other, so they cannot be merged.',
    framesEven: 'Even gaps',
    framesEvenDone: 'Every gap is now {count} pixels.',
    framesEvenAlready: 'The gaps are already even.',
    framesNoGap: 'No two frames face each other across a gap.',
    framesStraight: 'Straighten',
    framesHalfAcross: 'Split left and right',
    framesHalfDown: 'Split top and bottom',
    framesCopy: 'Duplicate',
    framesRemove: 'Remove frame',
    framesGone: 'Frame removed. Ctrl+Z brings it back.',
    framesNothing: 'Select a frame first.',
    framesNotFound: 'No edge was found there.',
    framesNoRoom: 'There is no room for a copy.',
    framesBad: 'That shape cannot be used: its sides would cross or it would be too thin.',
    framesCorners: 'A frame can have {count} corners at most.',
    framesThree: 'A frame needs at least three corners.',
    framesNoImage: 'The picture could not be loaded.',
    framesFind: 'Find the edge',
    framesFindHelp: 'Click a panel in the picture and its frame is found.',
    framesFinding: 'Looking for the edge',
    framesSuggest: 'Suggested frame. Click to add it.',
    framesOptions: 'Options',
    framesSnapFrames: 'Snap to other frames',
    framesSnapEdges: 'Snap to the picture edges',
    framesSnapGaps: 'Snap to equal gaps',
    framesGaps: 'Move both sides of a gap',
    framesSketch: 'Draw by dragging on the picture',
    framesGlass: 'Magnifier while dragging',
    framesSizes: 'Show sizes while dragging',
    framesTips: 'Show tips',
    framesTipInside: 'Drag to move. Ctrl+drag makes a copy.',
    framesTipSide: 'Drag to move this side. Double-click or right-click adds a point.',
    framesTipSideClick: 'Drag to move this side. Click to add a point.',
    framesTipCorner: 'Drag this corner anywhere. Double-click or right-click removes it.',
    framesTipGap: 'Drag to move both frames at this gap.',
    regionsLabel: 'Region painter',
    regionsTools: 'Painting tools',
    regionsMove: 'Move',
    regionsRegions: 'Regions',
    regionsPoint: '{name}, point at {x}, {y}',
    regionsLine: '{name}, line',
    regionsStart: '{name}, start of the line at {x}, {y}',
    regionsEnd: '{name}, end of the line at {x}, {y}',
    waitWorking: 'Working',
    waitThinking: 'Thinking',
    waitDrafting: 'Writing',
    waitSearching: 'Searching',
    waitReading: 'Reading',
    waitLoading: 'Loading',
    waitModel: 'Loading the model',
    waitQueued: 'Waiting in line',
    waitPlace: 'Waiting in line, place {n}',
    waitPicture: 'Making the picture',
    waitTool: 'Using a tool',
    waitConnecting: 'Connecting',
    waitSaving: 'Saving',
    waitListening: 'Listening',
    waitSpeaking: 'Speaking',
    waitSlow: 'This is taking longer than it should.',
    waitUsual: 'usually {time}',
    waitFailed: 'That did not work.',
    chatLabel: 'Conversation',
    chatNew: 'Go to the end. New messages: {count}',
    chatThoughts: 'Thoughts',
    chatThought: 'Thought for {time}',
    chatSeconds: '{n} s',
    chatSpeed: '{n} tokens/s',
    chatTokens: 'Tokens: {n}',
    chatRoom: '{used} of {total} used',
    chatVersion: '{n} of {total}',
    chatPrevious: 'Earlier version',
    chatNext: 'Later version',
    chatAgain: 'Answer again',
    chatEdit: 'Edit message',
    chatSend: 'Send',
    chatSources: 'Sources',
    chatRunning: 'running',
    chatDone: 'done',
    chatFailed: 'failed',
    chatDenied: 'not allowed',
    chatAsks: 'asks for permission',
    chatAllow: 'Allow',
    chatDeny: 'Do not allow',
    // the update part
    updateReady: 'A new version is ready.',
    updateReload: 'Reload',
    thinkWords: 'Words: {n}',
    thinkStopped: 'Thinking was interrupted',
    thinkFailed: 'Thinking failed',
    thinkCut: 'interrupted',
    mdWrap: 'Wrap long lines',
    mdAllLines: 'Show all {n} lines',
    mdMore: 'Show more',
    mdLess: 'Show less',
    mdDone: 'Done',
    mdNotDone: 'Not done',
    mdFoot: 'Note {n}',
    mdBack: 'Back to the text',
    mdTool: 'Tool',
    mdToolResult: 'Tool result',
    mdQuote: 'Quote',
    mdNote: 'Note',
    mdInfo: 'Info',
    mdTip: 'Tip',
    mdImportant: 'Important',
    mdWarning: 'Warning',
    mdCaution: 'Caution',
    mdDanger: 'Danger',
    // the parts themes and comfort
    themesMore: 'More themes',
    themeDark: 'Dark',
    themeLight: 'Light',
    comfortText: 'Text size',
    comfortTextNote: 'On top of the size set in the browser or the phone.',
    comfortSmall: 'Small',
    comfortStandard: 'Standard',
    comfortLarge: 'Large',
    comfortLarger: 'Larger',
    comfortLargest: 'Largest',
    comfortLines: 'Line spacing',
    comfortTight: 'Tight',
    comfortWide: 'Wide',
    comfortWider: 'Wider',
    comfortFont: 'Font',
    comfortFontNote: '“Easier to read” has wide, open letters, set a little apart.',
    comfortFontTheme: 'As the theme',
    comfortFontEasy: 'Easier to read',
    comfortFontSystem: 'Of this device',
    comfortFontSerif: 'Serif',
    comfortDensity: 'Density',
    comfortDensityNote: 'How close things stand to each other.',
    comfortCompact: 'Compact',
    comfortSpacious: 'Roomy',
    comfortContrast: 'Contrast',
    comfortSystem: 'As the system',
    comfortMore: 'More',
    comfortMotion: 'Motion',
    comfortMotionNote: 'Things that slide, fade and turn.',
    comfortLess: 'Less',
    comfortFull: 'Full',
    comfortSolid: 'Solid surfaces',
    comfortSolidNote: 'Nothing shines through menus and panels.',
    comfortReset: 'Back to standard',
    comfortSample: 'This is how it looks',
    comfortSampleText: 'A few lines to read, so you can see the size of the letters, the font and the room between the lines. Order 1081 for Illa and Oluf leaves on Monday at 10:15.',
    // the part themes: which one when
    themesDay: 'By day',
    themesNight: 'By night',
    // the part colour
    ownColour: 'Your own colour',
    ownPick: 'Pick a colour',
    ownCode: 'Colour code',
    ownFirst: 'Main colour',
    ownSecond: 'Second colour',
    ownSecondNote: 'For charts and small touches. Left empty, one that goes with the first.',
    ownWhen: 'Light or dark',
    ownCorners: 'Corners',
    ownSharp: 'Sharp',
    ownSoft: 'Soft',
    ownBlack: 'True black',
    ownBlackNote: 'For the dark side. On an OLED screen black pixels are off.',
    ownForget: 'Remove this theme',
    // the part gallery
    galleryLabel: 'Pictures and files',
    galleryEnd: 'Stop choosing',
    galleryMoreFailed: 'The rest could not be loaded.',
    // the part lanes
    lanesCount: 'Cards: {count}',
    lanesHint: 'The arrow keys go through the cards; with Alt they move the card.',
    lanesMoved: '{name}: {lane}, place {n} of {total}',
    lanesTo: 'Move to',
    lanesRename: 'Rename',
    lanesGone: '{name} removed',
    lanesAdd: 'Add a card',
    lanesNew: 'Title of the card',
    lanesEmpty: 'No cards here',
    lanesFold: 'Fold {name}',
    lanesUnfold: 'Open {name}',
    lanesMore: 'More for {name}',
    // the part composer
    composerText: 'Message',
    composerFiles: 'Add files',
    composerStop: 'Stop the answer',
    composerStopping: 'Stopping the answer',
    composerWaits: 'Goes out once the files are there',
    composerFailed: 'A file did not go through. Send it again or remove it.',
    composerBack: 'Not sent. Your message is back in the box.',
    composerUnquote: 'Remove the quote',
    composerLong: 'That is more than {count} characters.',
    composerLongFile: 'Attach as text',
    // the part voice
    voiceLabel: 'Voice input',
    voiceSpeak: 'Speak',
    voiceHint: 'Speak: press once, or hold while you talk',
    voiceStop: 'Stop listening',
    voiceDone: 'Done, use the words',
    voiceOpening: 'Opening the microphone',
    voiceAsking: 'Your browser is asking whether this page may use the microphone.',
    voiceLetGo: 'Let go when you are done. Slide away to cancel.',
    voiceAway: 'Let go to cancel',
    voiceNothing: 'Nothing heard yet. Is it the right microphone?',
    voiceWorking: 'Turning speech into text',
    voiceRefused: 'The microphone is blocked for this page. Open the page’s settings beside its address, allow the microphone, and try again.',
    voiceMissing: 'No microphone was found. Connect one and try again.',
    voiceInsecure: 'The microphone works only on a secure page, one whose address begins with https.',
    voiceBroken: 'The microphone did not open. Another program may be using it.',
    voiceFailed: 'The words could not be made out. What you said is not lost: try again.',
    voiceEmpty: 'No words were heard.',
    voiceAgain: 'Speak again',
    voiceUse: 'Use these words',
    voiceMicrophone: 'Microphone',
    voiceDefault: 'The device’s choice',
    // the part diff
    diffLabel: 'What changed',
    diffCounts: 'Added: {added}, removed: {removed}',
    diffSame: 'No differences',
    diffHidden: 'Unchanged lines: {count}',
    diffDown: 'Show more below the change above',
    diffUp: 'Show more above the change below',
    diffFrom: 'Line {n}',
    diffOldLine: 'Old line',
    diffNewLine: 'New line',
    diffText: 'Text',
    diffNew: 'New file',
    diffGone: 'File deleted',
    diffBinary: 'Not a text file',
    diffNoEndOld: 'The old text has no line break at its end',
    diffNoEndNew: 'The new text has no line break at its end',
    diffFiles: 'Files: {count}',
    diffView: 'View',
    diffOne: 'One column',
    diffSide: 'Side by side',
    diffWrap: 'Wrap long lines',
    diffPrevious: 'Previous change',
    diffNext: 'Next change',
    diffAt: 'Change {n} of {total}',
    diffCopyNew: 'Copy the new text',
    diffCopyOld: 'Copy the old text',
    diffCopyPatch: 'Copy as a patch',
    // the part approvals
    approvalsLabel: 'Requests to allow',
    approvalNeeds: 'Needs your answer',
    approvalAsks: '{name} asks',
    approvalNew: 'Needs your answer: {name}',
    approvalWaiting: 'Waiting for you: {count}',
    approvalOnce: 'Allow once',
    approvalAlways: 'Always allow',
    approvalNo: 'Do not allow',
    approvalNoWhy: 'No, and say why',
    approvalReason: 'Why not, or what to do instead',
    approvalAllowAll: 'Allow all once',
    approvalDenyAll: 'Allow none',
    approvalAllowed: 'Allowed',
    approvalDenied: 'Not allowed',
    approvalExpired: 'Expired, nobody answered',
    approvalDidAllow: 'Allowed: {name}',
    approvalDidAlways: 'Always allowed from now on: {name}',
    approvalDidDeny: 'Not allowed: {name}',
    approvalDidExpire: 'Not answered in time: {name}',
    approvalLeft: '{time} left',
    approvalFailed: 'The answer did not get through. Try again.',
    approvalArgs: 'Details',
    approvalCommand: 'Command',
    approvalChange: 'Change',
    // the part reactions
    reactionsLabel: 'Reactions',
    reactionsAdd: 'React',
    reactionsAll: 'More of them',
    reactionsYou: 'You',
    reactionsMore: '{count} more',
    reactionsWho: 'Who reacted',
    reactionsOn: '{emoji} added',
    reactionsOff: '{emoji} taken away',
    reactionsFailed: 'Your reaction was not saved.',
    // the part compare
    compareLabel: 'Compare',
    compareBefore: 'Before',
    compareAfter: 'After',
    compareSlide: 'Divider',
    compareSide: 'Side by side',
    compareOver: 'See-through',
    compareFlicker: 'Take turns',
    compareDifference: 'Difference',
    compareAmount: 'How much shows through',
    comparePace: 'Pace',
    compareSwap: 'Swap the two',
    compareWith: 'Compare with {name}',
    compareOther: 'Go to the other one, then press Compare again.',
    // the part crop
    cropLabel: 'Edit the picture',
    cropCrop: 'Crop',
    cropLight: 'Light',
    cropMask: 'Mask',
    cropFile: 'File',
    cropMove: 'Picture. The arrows move it, plus and minus change its size.',
    cropPaint: 'Picture. The arrows move the brush, holding Space paints.',
    cropShape: 'Shape',
    cropFree: 'Free',
    cropOriginal: 'Original',
    cropSquare: 'Square',
    cropCircle: 'Circle',
    cropTurnShape: 'Press again to turn the shape',
    cropLeft: 'Turn left',
    cropRight: 'Turn right',
    cropFlipX: 'Swap left and right',
    cropFlipY: 'Swap top and bottom',
    cropStraighten: 'Straighten',
    cropEdgeLeft: 'Left edge',
    cropEdgeRight: 'Right edge',
    cropEdgeTop: 'Top edge',
    cropEdgeBottom: 'Bottom edge',
    cropBright: 'Brightness',
    cropContrast: 'Contrast',
    cropColour: 'Colour',
    cropWarmth: 'Warmth',
    cropBefore: 'Before and after',
    cropBrush: 'Brush',
    cropLasso: 'Draw around',
    cropErase: 'Erase',
    cropInvert: 'Invert',
    cropSoft: 'Soft edge',
    cropWidth: 'Width',
    cropHeight: 'Height',
    cropType: 'File type',
    cropQuality: 'Quality',
    cropReset: 'Start again',
    // the charts part
    chartTable: 'Show as table',
    chartPicture: 'Show as chart',
    chartDownload: 'Download',
    chartPng: 'Picture (PNG)',
    chartSvg: 'Drawing (SVG)',
    chartCsv: 'Numbers (CSV)',
    chartEmpty: 'No numbers yet.',
    chartLoading: 'Loading the chart',
    chartFailed: 'The chart could not be loaded.',
    chartKeys: 'The arrow keys go from value to value.',
    chartRange: 'Values: {count}. Lowest {low} ({lowAt}), highest {high} ({highAt})',
    chartTotal: 'Total',
    chartBonus: 'Bonus',
    chartTarget: 'Target',
    chartUsual: 'Usual range',
    chartNone: 'no value',
    chartSecond: 'Change',
    chartUp: 'up {value}',
    chartDown: 'down {value}',
    // the part numbers
    numbersChanged: 'changed',
    numbersReset: 'Reset {name} to {value}',
    numbersPresets: 'Presets',
    makerName: 'Name',
    makerNameHint: 'Give it a name',
    makerHear: 'Hear it speak',
    makerHearStop: 'Stop speaking',
    makerHearLine: 'Hello! How does my mouth look when I talk? We were often five or more, and above all we laughed.',
    makerDone: 'All its faces are drawn. You can save it and leave.',
    // the part timeline
    timelinePlay: 'Play',
    timelinePause: 'Pause',
    timelineTime: 'Time',
    timelineSnap: 'Snap',
    timelineLoop: 'Loop',
    timelineLoopStart: 'Loop start',
    timelineLoopEnd: 'Loop end',
    timelineCopy: 'Copy the event',
    timelineDelete: 'Delete the event',
    timelineZoomIn: 'Zoom in',
    timelineZoomOut: 'Zoom out',
    timelineSeconds: '{value} s',
    timelineFrame: 'frame {value}',
    timelineSpan: '{from} to {to}',
    timelineAt: 'at {at}',
    timelineEmpty: 'No events yet',
    timelineKeys: 'Arrow keys move it by a frame, Page Up and Page Down by a second. With Shift the arrows move its end, with Alt its start. Up and down change the row. Delete removes it, Ctrl+D copies it.',
    timelineCopied: '{name} copied',
    timelineGone: '{name} deleted',
    makerZoomFace: 'Zoom to the face',
    makerZoomAll: 'Whole picture',
    makerEyeTurn: 'Turn the eye',
    makerHalf: 'Move',
    makerHalfTop: 'Where it hangs from',
    makerHalfLow: 'Height',
    makerHalfWide: 'Width',
    makerHalfReset: 'Start over: both halves back to your two taps',
    makerChestMeet: 'Which one is in front: tap to change it',
    makerChestMeets: 'Where they meet',
    makerMeetLine: 'A line between them',
    makerMeetLeft: 'The left one in front',
    makerMeetRight: 'The right one in front',
    makerChestWears: 'What is worn over it',
    makerWearFollows: 'Follows the shape',
    makerWearHangs: 'Hangs straight',
    makerWearHard: 'Is firm and hardly gives',
    makerUnder: 'Generate what is underneath',
    makerUnderFree: 'Back to the free fill',
    makerUnderNone: 'Nothing is hidden there that could be painted. Check the dots of the chest, then try again.',
    makerUnderWorks: 'Painting. {seconds} s so far.',
    makerChestWorn: 'What it is, in words',
    makerWornHint: 'For example: a white top with blue stripes',
    makerAdjustIt: 'Adjust',
    makerTryHere: 'Try it',
    makerTryHint: 'Press, drag and let go: it moves as it will in the app.',
    makerPreview: 'Preview',
    makerAtRest: 'At rest',
    makerTalking: 'Talking',
    makerTurning: 'Turning its head',
    makerMoving: 'Moving',
    makerWillShut: 'Its mouth will stay shut when it talks.',
    makerStaysShut: 'Its mouth stays shut, as you chose.',
    makerBend: 'Bend its mouth',
    makerKeepShut: 'Keep it shut',
    makerBentTalk: 'It talks with the mouth of the picture, bent. A drawn mouth looks better.',
    makerViewed: 'How much is seen',
    makerViewFace: 'Face',
    makerViewShoulders: 'Head and shoulders',
    makerViewWaist: 'To the waist',
    makerViewWhole: 'Whole picture',
    makerFrameIt: 'Set what this shows',
    makerFrameDone: 'Done',
    makerFrameAuto: 'Back to automatic',
    makerFrameHint: 'Drag the frame to move it, a corner to resize it. A round frame shows only the circle.',
    makerFrameMove: 'The frame',
    makerFrameSize: 'Size of the frame',
    makerNotOpen: 'This character was not made from a picture here, so it cannot be changed here.',
    makerStartOver: 'Start over from the picture',
    makerStartOverMore: 'Its drawn faces are made again. The marks, the name, the view and the chest stay.',
    makerStartedOver: 'Its drawn faces are gone. Everything else is as it was.',
    makerDrop: 'Drop in any picture with a face',
    makerDropMore: 'A photo, a drawing, a pet, a toy. It stays on this device.',
    makerChoose: 'Choose a picture',
    makerCamera: 'Take a photo',
    makerOther: 'Another picture',
    makerFinding: 'Looking for the face',
    makerLoading: 'Opening the picture',
    makerAsking: 'Asking {provider} where the face is',
    makerDrawing: 'Drawing. This can take a minute.',
    makerStop: 'Stop',
    makerTapHelp: 'No face found here yet, so show it with a few taps.',
    makerTapEye: 'Tap the middle of an eye',
    makerTapEye2: 'Tap the other eye',
    makerTapMouth: 'Tap the middle of the mouth',
    makerNoEye: 'There is no eye',
    makerOneEye: 'Only one eye shows',
    makerNoMouth: 'There is no mouth',
    makerNothing: 'With no eyes and no mouth there is nothing to move. Tap at least one.',
    makerAdjust: 'Drag a dot if something is off.',
    makerAgain: 'Show it with taps',
    makerFind: 'Find the face again',
    makerAsk: 'Ask {provider}',
    makerEye: 'Eye',
    makerEyeWide: 'Width of the eye',
    makerEyeHigh: 'Height of the eye',
    makerMouth: 'Mouth',
    makerMouthLeft: 'Left corner of the mouth',
    makerMouthRight: 'Right corner of the mouth',
    makerUpper: 'Upper lip',
    makerLower: 'Lower lip',
    makerChin: 'Chin',
    makerTryIt: 'How it moves',
    makerTalk: 'See it talk',
    makerListen: 'Listen',
    makerThink: 'Think',
    makerHappy: 'Happy',
    makerWorried: 'Worried',
    makerLaugh: 'Laugh',
    makerHello: 'Hello! This is me, out of your picture. I can talk, listen and think, and now and then I blink.',
    makerBlinks: 'The eyes move',
    makerTalks: 'The mouth moves',
    makerTeeth: 'It has teeth',
    makerCutout: 'Take the background away',
    makerCutting: 'Taking the background away',
    makerNoCutout: 'This background cannot be taken away by itself.',
    makerOpens: 'How far the mouth opens',
    makerShows: 'How much of the picture shows',
    makerFront: 'Draw it from the front',
    makerDescribe: 'Describe a character',
    makerDescribeMore: 'It is drawn for you, and talks.',
    makerWithBody: 'With its upper body and arms',
    makerScene: 'With a place behind it',
    makerSceneHint: 'A quiet harbour at dusk',
    makerDescribeHint: 'An old sailor with a red cap, oil painting',
    makerMake: 'Draw it',
    makerCost: 'One picture, about ${usd}.',
    makerCostPlan: 'One picture from your plan.',
    makerCostNone: 'One picture.',
    makerGoesTo: 'Your picture is sent to {provider}.',
    makerGoesWords: 'Your words are sent to {provider}.',
    makerGo: 'Send it',
    makerProvider: 'the picture service',
    makerMore: 'What else moves',
    makerAddPiece: 'An ear, a tail, hair',
    makerAddTop: 'Put a hat or glasses on it',
    makerAddArms: 'Find the arms',
    makerNoArms: 'No arm here that can move freely.',
    makerAddChest: 'A chest',
    makerTapChest1: 'Tap the middle of the one half',
    makerTapChest2: 'Now the middle of the other',
    makerChest: 'Moves with its own weight',
    makerNoChest: 'Its outline could not be found here, so the chest stays still.',
    makerHow: 'How it moves',
    makerHowMuch: 'How much it moves',
    makerMuchCalm: 'Calm',
    makerMuchNatural: 'Natural',
    makerMuchLively: 'Lively',
    makerRemove: 'Remove',
    makerTapShow: 'Show it on the picture.',
    makerTapRoot: 'Tap where it is attached',
    makerTapTip: 'Now tap its tip',
    makerRoot: 'Where it is attached',
    makerTip: 'Its tip',
    makerExtra: 'Picture on top',
    makerExtraSize: 'Size of the picture',
    makerGoes: 'Goes with the head',
    makerSways: 'Sways',
    makerTwitches: 'Twitches now and then',
    makerBounces: 'Bounces with the voice',
    makerWags: 'Wags when glad',
    makerFeels: 'Shows the mood',
    makerWaves: 'Waves hello',
    makerHangs: 'Hangs and swings, like a pigtail',
    makerPerks: 'An ear: shows the mood, twitches',
    makerStays: 'Stays still',
    makerSmoothing: 'It talks. The last step makes it smooth: {done} of {count}. You can wait for it, or use it as it is.',
    makerSmoothOffer: 'It can talk more smoothly, with pictures drawn between its faces.',
    makerSmoothAgain: 'Make it smooth',
    makerSmoothFailed: 'It could not be made smoother: {why} It talks as it is.',
    makerSmoothNone: 'There was nothing to draw between.',
    makerFetchNets: 'Fetch them',
    makerFetching: 'Fetching: {done}%.',
    makerLookAgain: 'Look again',
    makerHelloStill: 'Hello! This is me, out of your picture. I breathe, look around and blink. My mouth stays shut until it is drawn.',
    makerToTalk: 'To let it talk, connect an image service.',
    makerConnect: 'Connect a service',
    makerDrawnTalk: 'To let it talk, its mouth is drawn from your picture.',
    makerLetTalk: 'Let it talk',
    makerSpecial: 'Anything special about the face to keep?',
    makerSpecialHint: 'braces, a mole beside the mouth',
    makerPhotoDrawn: 'A person in a photo becomes a drawn character: drawings talk well, photos do not yet. Which look?',
    makerDrawingLook: 'Drawing your character. This can take a minute.',
    makerAlreadyDrawn: 'It is a drawing already',
    makerKeepPhoto: 'Keep the photo',
    makerOtherLook: 'Another look',
    makerStyleFilm: '3D film',
    makerStyleFlat: 'Flat',
    makerStyleComic: 'Bold lines',
    makerStyleCartoon: 'Classic cartoon',
    makerStyleAnime: 'Anime',
    makerStyleGouache: 'Storybook',
    makerStyleClay: 'Clay',
    makerThenSmooth: 'After that it talks, and this computer makes it smooth in about {minutes} min. more.',
    makerDrawingFaces: 'Its mouth and eyes are being drawn: {done} of {count}.',
    makerStopped: 'Stopped: {done} of {count} are there.',
    makerSomeOff: 'Did not work: {names}. It does without.',
    makerOnlyNew: 'To let it talk, the service has to change a picture. This one only draws new ones.',
    makerNoService: 'Its mouth stays shut: there is no image service here. A picture of the same face with the mouth open, added under "Its faces", does it too.',
    makerTakes: 'It takes about {minutes} min.',
    makerTakesMore: 'About {minutes} min. more.',
    makerTakesSeconds: 'It takes about {seconds} seconds.',
    makerMany: '{count} pictures, about ${usd}.',
    makerManyPlan: '{count} pictures from your plan.',
    makerManyNone: '{count} pictures.',
    makerRetry: 'Draw it again',
    makerGoOn: 'Go on',
    makerNotFront: 'This face looks to the side, so its variants may not fit.',
    makerService: 'Image service',
    makerFaces: 'Its faces',
    makerFacesMore: 'Each is the same head with one thing changed. It does without the ones that are missing.',
    makerAllFaces: 'Draw the others too',
    makerMadeOf: '{done} of {count}',
    makerRedraw: 'Draw it again',
    makerDrawIt: 'Draw it',
    makerUseAnyway: 'Use it anyway',
    makerLeaveOut: 'Leave it out',
    makerUseAgain: 'Use it',
    makerOwnPicture: 'A picture of mine',
    makerFaceOpen: 'Open',
    makerFaceWide: 'Wide',
    makerFaceRound: 'Round',
    makerFaceTeeth: 'Teeth',
    makerFaceSmall: 'Small',
    makerFaceAjar: 'Just open',
    makerFaceSoft: 'Softly round',
    makerFaceHalf: 'Eyes half shut',
    makerFaceLaugh: 'Laughing quietly',
    makerFaceShut: 'Eyes shut',
    makerFaceSmile: 'Smile',
    makerFaceFrown: 'Frown',
    makerFaceHappy: 'Happy',
    makerFaceSad: 'Sad',
    makerFaceSurprised: 'Surprised',
    makerFaceAngry: 'Angry',
    makerFaceLeft: 'Turned left',
    makerFaceRight: 'Turned right',
    makerFaceScene: 'Place behind',
    makerIsEmpty: 'not made',
    makerIsWaiting: 'waiting',
    makerIsDrawing: 'being drawn',
    makerIsChecking: 'being checked',
    makerIsReady: 'in use',
    makerIsUsed: 'in use, although the check said no',
    makerIsDoubt: 'not used',
    makerIsOut: 'left out',
    makerIsFailed: 'did not work',
    makerMuchMore: 'It shows more than was asked for. It is used all the same.',
    makerBadHead: 'This is not the same head any more.',
    makerBadSmall: 'It opens hardly more than the mouth that is just open.',
    makerBadStep: 'It does not lie between the resting picture and the full one.',
    makerBadMore: 'It changed more than the mouth: the colours around it are not the same.',
    makerBadFace: 'No face can be found in it.',
    makerBadSame: 'Nothing has changed.',
    makerBadOpen: 'The mouth is not open.',
    makerBadRound: 'The mouth is not round.',
    makerBadShut: 'The eyes are not shut.',
    makerBadTurn: 'The head has not turned.',
    makerBadSide: 'The head turned to the other side.',
    makerStillLooking: 'Still looking for the face',
    makerTapEarly: 'You can also show it yourself:',
    makerCanAsk: '{provider} can look for it.',
    makerNotSeen: '{provider} did not find it either.',
    makerWhichFace: 'Which face?',
    makerOneFace: 'Face {n}',
    makerWrong: 'It is an animal',
    makerFix: 'Something is off? Put it right',
    makerUse: 'Save character',
    makerUseIn: 'Save to {app}',
    makerSave: 'Save as a file',
    makerFileName: 'character',
    makerNamed: '“{name}”',
    makerUnnamed: 'Your character',
    makerUnsaved: '{name} is not saved yet.',
    makerUnsavedIn: '{name} is not saved yet. Save puts it in {app}.',
    makerUnsavedFile: '{name} is not saved yet. Save puts a file in your downloads.',
    makerUnsavedAgain: '{name} has changed since it was saved.',
    makerUnsavedEarly: '{name} is still being drawn. Save keeps what is there so far.',
    makerFiledOnly: 'The file is in your downloads. {name} is not saved here yet.',
    makerSaving: 'Saving {name}…',
    makerSavedIn: '{name} is saved in {app}.',
    makerSavedHere: '{name} is saved.',
    makerSavedFile: '{name} is saved as {file}. It is in your downloads.',
    makerNotSaved: '{name} is not saved: {why}. Nothing is lost, try again.',
    makerNoAnswer: 'no answer came',
    makerStartAgain: 'Start again',
    makerStartAgainMore: 'Puts this character aside and starts with a new picture',
    makerAside: '{name} is put aside. The next picture takes its place.',
    makerBringBack: 'Bring it back',
    makerNotPicture: 'That is not a picture.',
    makerEmptyPicture: 'That picture is empty.',
    makerCantOpen: 'That picture could not be opened.',
    makerCantRead: 'That file could not be read.',
    makerElsewhere: 'That picture is on another site, which does not lend it out. Save it first, then choose the file.',
    makerNotRead: 'The answer about the picture could not be read.',
    makerNoPicture: 'No picture came back.',
    makerFailed: 'That did not work: {why}'
  };
  // The languages in locales/ besides English (a test compares them with the folder).
  var SHIPPED = ['ar', 'de', 'es', 'fr', 'ja', 'pt', 'zh'];
  var table = {};
  var appWords = {};  // words the app set itself: a file loaded by the page's lang keeps them

  function resetStrings() {
    table = {};
    appWords = {};
    for (var k in DEFAULTS) if (Object.prototype.hasOwnProperty.call(DEFAULTS, k)) table[k] = DEFAULTS[k];
    return strings();
  }

  function strings() {
    var copy = {};
    for (var k in table) if (Object.prototype.hasOwnProperty.call(table, k)) copy[k] = table[k];
    return copy;
  }

  function merge(map, own) {
    if (map && typeof map === 'object') {
      for (var k in map) {
        if (Object.prototype.hasOwnProperty.call(map, k) && k.charAt(0) !== '$' && typeof map[k] === 'string') {
          if (own === false && Object.prototype.hasOwnProperty.call(appWords, k)) continue;
          table[k] = map[k];
          if (own) appWords[k] = true;
          else delete appWords[k];  // loadLocale() replaced it
        }
      }
    }
    labelPickers();
    // The other parts write their words again.
    if (typeof global.CustomEvent === 'function') doc.dispatchEvent(new global.CustomEvent('ui-strings'));
    return strings();
  }

  function setStrings(map) { return merge(map, true); }

  // The theme picker's own words ("Match system") belong to ui-theme.js, which has no string
  // table: hand it ours.
  function labelPickers() {
    var T = global.UITheme;
    if (!T || typeof T.setLabels !== 'function') return;
    // English is what the picker has already, unless we changed it: the app may have set its own.
    var words = {}, keys = { label: 'theme', systemLabel: 'matchSystem', coreLabel: 'themesCore', optInLabel: 'themesOptIn' };
    for (var k in keys) {
      var w = t(keys[k]), foreign = w !== DEFAULTS[keys[k]];
      if (foreign || given[k]) words[k] = w;
      given[k] = foreign;
    }
    T.setLabels(words);
  }
  var given = {};

  // Names a control with no text; again when the language changes, unless the app renamed it.
  function name(node, key) {
    var now = node.getAttribute('aria-label');
    if (now !== null && now !== node.__uiNamed) return;
    node.__uiNamed = t(key, node);
    node.setAttribute('aria-label', node.__uiNamed);
  }

  function kebab(key) {
    return key.replace(/([A-Z])/g, function (c) { return '-' + c.toLowerCase(); });
  }

  // A word by key. `el` (optional) lets a data-ui-str-<key> attribute on it or an
  // ancestor win; `vars` fills {placeholders}.
  function t(key, el, vars) {
    var text = null;
    if (el && el.closest) {
      var holder = el.closest('[data-ui-str-' + kebab(key) + ']');
      if (holder) text = holder.getAttribute('data-ui-str-' + kebab(key));
    }
    if (text === null) text = doc.documentElement.getAttribute('data-ui-str-' + kebab(key));
    if (text === null) text = Object.prototype.hasOwnProperty.call(table, key) ? table[key] : (DEFAULTS[key] || key);
    if (vars) {
      text = text.replace(/\{(\w+)\}/g, function (m, name) {
        return Object.prototype.hasOwnProperty.call(vars, name) ? String(vars[name]) : m;
      });
    }
    return text;
  }

  function locale() {
    return doc.documentElement.lang || (global.navigator && global.navigator.language) || 'en';
  }

  // Fetch <this file's folder>/locales/<lang>.json and merge it over the current words.
  // Tries the full tag (pt-BR) then the language (pt). English is built in:
  // loadLocale('en') restores it. Resolves true when a file was applied.
  // Only the newest loadLocale() call applies (an app's loadLocale('ja') and
  // data-locale="auto" may both be in flight), and a language file's words replace the
  // previous file's: a word the new file lacks goes back to English, while words set with
  // setStrings() that no earlier file set survive. A call that finds no file leaves the
  // words as they are.
  var localeCall = 0;
  var localeWords = [];

  function loadLocale(lang, url) {
    follow = false;  // the app chooses from here on
    return load(lang, url, false);
  }

  function load(lang, url, auto) {
    var call = ++localeCall;
    lang = String(lang || locale()).toLowerCase().replace(/_/g, '-');
    if (!url && /^en(-|$)/.test(lang)) {  // English is built in
      if (auto) forget({});
      else resetStrings();
      localeWords = [];
      labelPickers();
      init(doc);
      return Promise.resolve(true);
    }
    if (typeof global.fetch !== 'function') return Promise.resolve(false);
    var tries = url ? [url] : [base + 'locales/' + lang + '.json'];
    if (!url && lang.indexOf('-') > 0) tries.push(base + 'locales/' + lang.split('-')[0] + '.json');
    function attempt(i) {
      if (i >= tries.length) {
        if (auto && localeWords.length) {  // the page changed to a language without a file: English, not the last one
          forget({});
          localeWords = [];
          labelPickers();
          init(doc);
        }
        return Promise.resolve(false);
      }
      return global.fetch(tries[i], { credentials: 'same-origin' }).then(function (r) {
        if (!r.ok) throw new Error('HTTP ' + r.status);
        return r.json();
      }).then(function (map) {
        if (call !== localeCall) return false;  // a later call won
        forget(map);
        merge(map, auto ? false : undefined);
        localeWords = Object.keys(map).filter(function (k) { return k.charAt(0) !== '$' && typeof map[k] === 'string'; });
        init(doc);
        return true;
      }).catch(function () { return call === localeCall ? attempt(i + 1) : false; });
    }
    return attempt(0);
  }

  // Words of the previous language file that `map` does not replace go back to English.
  function forget(map) {
    for (var w = 0; w < localeWords.length; w++) {
      var key = localeWords[w];
      if (Object.prototype.hasOwnProperty.call(map, key) || Object.prototype.hasOwnProperty.call(appWords, key)) continue;
      if (Object.prototype.hasOwnProperty.call(DEFAULTS, key)) table[key] = DEFAULTS[key];
      else delete table[key];
    }
  }

  // The words follow <html lang> until the app says otherwise. Only a language that ships is
  // asked for, so a page in English or in any other language costs no request.
  // data-locale="auto" is the app saying that its languages are there, its own files included
  // (locales/nl.json, locales/zh-tw.json): any language is asked for, the browser's when the
  // page names none.
  var follow = false;
  var TRADITIONAL = /^zh[-_](?!hans\b)(.*[-_])?(hant|tw|hk|mo)\b/i;  // zh.json is Simplified Chinese: not for these pages unasked
  var followed = null;
  function followPage() {
    if (!follow) return;
    var base2 = String(doc.documentElement.lang || '').toLowerCase().split(/[-_]/)[0];
    var want = wanted === 'auto' ? locale().toLowerCase() : SHIPPED.indexOf(base2) >= 0 && !TRADITIONAL.test(doc.documentElement.lang) ? base2 : 'en';
    if (/^en(-|$)/.test(want)) want = 'en';
    if (want === followed || (want === 'en' && followed === null)) return;
    followed = want;
    load(want, null, true);
  }

  // Locale-aware numbers and dates (Intl), in the page's language.
  function formatNumber(value, options) {
    try { return new Intl.NumberFormat(locale(), options).format(value); } catch (e) { return String(value); }
  }

  function formatDate(value, options) {
    var d = value instanceof Date ? value : new Date(value);
    try {
      return new Intl.DateTimeFormat(locale(), options || { dateStyle: 'medium', timeStyle: 'short' }).format(d);
    } catch (e) { return String(value); }
  }

  /* ---- DOM helpers ------------------------------------------------------ */

  // A size as people read it, 1000 to the step: 512 bytes, 1.5 kB, 41 GB.
  function fileSize(bytes) {
    var units = ['byte', 'kilobyte', 'megabyte', 'gigabyte', 'terabyte'];
    var n = Math.max(0, +bytes || 0), i = 0;
    while (n >= 1000 && i < units.length - 1) { n /= 1000; i++; }
    try { return new Intl.NumberFormat(locale(), { style: 'unit', unit: units[i], unitDisplay: i ? 'short' : 'long', maximumFractionDigits: n < 10 && i ? 1 : 0 }).format(n); } catch (e) { return Math.round(n * 10) / 10 + ' ' + ['B', 'kB', 'MB', 'GB', 'TB'][i]; }
  }

  /*@piece times*/
  // "just now", "3 minutes ago", "2 hours ago", "yesterday", then the date; the same way ahead.
  function ago(value, from) {
    var d = value instanceof Date ? value : new Date(value);
    var s = (Date.now() - d.getTime()) / 1000, size = Math.abs(s), unit, n;
    if (!isFinite(s)) return String(value);
    if (size < 60) return t('timeNow', from);
    if (size < 3600) { unit = 'minute'; n = Math.floor(size / 60); }
    else if (size < 86400) { unit = 'hour'; n = Math.floor(size / 3600); }
    else if (Math.abs(Math.round((new Date().setHours(0, 0, 0, 0) - new Date(d).setHours(0, 0, 0, 0)) / 864e5)) === 1) { unit = 'day'; n = 1; }
    else return formatDate(d, { dateStyle: 'medium' });
    try { return new Intl.RelativeTimeFormat(locale(), { numeric: 'auto' }).format(s < 0 ? n : -n, unit); } catch (e) { return formatDate(d); }
  }
  function timeAgo(value) { return ago(value); }

  // How long something took or takes, in its two largest units: "45 sec", "2 min 30 sec", "1 hr 5 min", "3 days 4 hr".
  function duration(ms) {
    var s = Math.max(0, Math.round((+ms || 0) / 1000));
    var step = s >= 86400 ? 3600 : s >= 3600 ? 60 : 1;
    s = Math.round(s / step) * step;
    var list = [['day', Math.floor(s / 86400)], ['hour', Math.floor(s / 3600) % 24], ['minute', Math.floor(s / 60) % 60], ['second', s % 60]]
      .filter(function (p) { return p[1]; });
    if (!list.length) list = [['second', 0]];
    var words = list.slice(0, 2).map(function (p) { return formatNumber(p[1], { style: 'unit', unit: p[0], unitDisplay: 'short' }); });
    try { return new Intl.ListFormat(locale(), { type: 'unit', style: 'narrow' }).format(words); } catch (e) { return words.join(' '); }
  }

  // <time datetime="..." data-ui-ago> says how long ago, and goes on saying it. One timer for the
  // page; none while the tab is hidden or there is nothing to keep current.
  var agoTimer = 0;
  function tickAgo() {
    global.clearTimeout(agoTimer);
    var list = doc.querySelectorAll('time[data-ui-ago][datetime]');
    [].forEach.call(list, function (n) {
      var text = ago(n.getAttribute('datetime'), n);
      if (n.textContent !== text) n.textContent = text;
    });
    if (list.length && !doc.hidden) agoTimer = global.setTimeout(tickAgo, 15000);
  }
  doc.addEventListener('visibilitychange', tickAgo);
  doc.addEventListener('ui-strings', tickAgo);
  /*@end*/

  /*@piece states*/
  // The fault card's own words, written again when the language changes.
  function faultWords() {
    [].forEach.call(doc.querySelectorAll('.ui-fault [data-ui-word]'), function (n) { fill(n, n.getAttribute('data-ui-word')); });
  }
  doc.addEventListener('ui-strings', faultWords);

  // empty({ icon, title, text, action: { label, onClick, href } }): the .ui-empty block, to put where the things would be.
  function empty(opts) {
    var o = opts || {}, a = o.action;
    return build('div', { class: 'ui-empty' },
      o.icon && icon(o.icon, { className: 'ui-empty__icon' }),
      o.title && build('h3', { class: 'ui-empty__title', text: o.title }),
      o.text && build('p', { class: 'ui-empty__desc', text: o.text }),
      a && build('div', { class: 'ui-empty__actions' }, build(a.href ? 'a' : 'button',
        { class: 'ui-btn ui-btn--primary', type: a.href ? null : 'button', href: a.href || null, text: a.label, on: a.onClick ? { click: a.onClick } : null })));
  }

  // fault({ title, text, retry, details }): a card that says something failed. With `retry` it has Try again,
  // busy until the promise retry gives has ended; what comes then is the app's: replace the card, or leave it.
  function fault(opts) {
    var o = opts || {}, busy = false;
    var word = function (tag, cls, key) { var n = build(tag, { class: cls, 'data-ui-word': key }); fill(n, key); return n; };
    var again = o.retry && word('button', 'ui-btn ui-btn--primary', 'faultRetry');
    if (again) {
      again.type = 'button';
      again.addEventListener('click', function () {
        if (busy) return;
        busy = true;
        again.setAttribute('aria-busy', 'true');
        var done = function () { busy = false; again.removeAttribute('aria-busy'); };
        new Promise(function (resolve) { resolve(o.retry()); }).then(done, function (e) { done(); global.console.error('UIComponents.fault: retry failed', e); });
      });
    }
    var details = o.details && String(o.details.stack || o.details);
    return build('div', { class: 'ui-empty ui-fault', role: 'alert' },
      icon('triangle-alert', { className: 'ui-empty__icon' }),
      o.title ? build('h3', { class: 'ui-empty__title', text: o.title }) : word('h3', 'ui-empty__title', 'faultTitle'),
      o.text && build('p', { class: 'ui-empty__desc', text: o.text }),
      again && build('div', { class: 'ui-empty__actions' }, again),
      details && build('details', { class: 'ui-details ui-fault__details' }, word('summary', null, 'faultDetails'), build('pre', { text: details })));
  }
  /*@end*/

  function el(tag, cls, text) {
    var node = doc.createElement(tag);
    if (cls) node.className = cls;
    if (text != null && text !== '') node.textContent = String(text);
    return node;
  }

  // Take an element out of sight through the CSSOM (allowed under a strict CSP, where a
  // style attribute is not). `fixed` keeps a focusable helper from scrolling the page.
  function hide(node, fixed) {
    var st = node.style;
    st.position = fixed ? 'fixed' : 'absolute';
    st.top = '0';
    st.insetInlineStart = '0';
    st.width = fixed ? '1px' : '0';
    st.height = fixed ? '1px' : '0';
    st.padding = '0';
    st.border = '0';
    st.overflow = 'hidden';
    st.opacity = '0';
  }

  function options(arg) {
    return typeof arg === 'object' && arg !== null ? arg : { message: arg == null ? '' : String(arg) };
  }

  var uid = 0;

  // A polite live region for messages that have no element of their own
  // (copied, a validation error). Reusing one node lets screen readers announce
  // each change.
  var live = null;
  var liveTimer = null;

  // While a modal <dialog> is open the rest of the page is inert: nothing there can
  // take focus or a selection, and screen readers skip it. A node these helpers add
  // goes into the dialog that holds `node`, else the topmost open modal, else <body>.
  function layer(node) {
    var d = node && node.closest ? node.closest('dialog[open]') : null;
    if (d) return d;
    var open = doc.querySelectorAll('dialog[open]');
    for (var i = open.length - 1; i >= 0; i--) {
      var modal = false;
      try { modal = open[i].matches(':modal'); } catch (e) { modal = false; }
      if (modal) return open[i];
    }
    return doc.body;
  }

  function liveNode() {
    var node = el('div', 'ui-visually-hidden');
    node.setAttribute('role', 'status');
    node.setAttribute('aria-live', 'polite');
    node.setAttribute('data-ui-live', '');
    // Out of sight without the stylesheet too.
    var st = node.style;
    st.position = 'absolute';
    st.width = st.height = '1px';
    st.overflow = 'hidden';
    st.clipPath = 'inset(50%)';
    return node;
  }

  function fire(control, type) {
    var e;
    try { e = new global.Event(type, { bubbles: true }); } catch (err) { e = doc.createEvent('Event'); e.initEvent(type, true, false); }
    control.dispatchEvent(e);
  }

  function usable(node) {
    return !node.disabled && node.getAttribute('aria-disabled') !== 'true' && !node.hidden &&
      node.getClientRects().length > 0;
  }

  function fill(node, key, vars) {
    if (!node) return;
    var word = t(key, node, vars);
    if (node.firstElementChild && !node.textContent.trim()) {
      if (!node.hasAttribute('aria-label') || node.__uiWord) {
        node.setAttribute('aria-label', word);
        node.__uiWord = true;
        if (!node.hasAttribute('role') && !/^(BUTTON|A)$/.test(node.tagName)) node.setAttribute('role', 'img');
      }
      return;
    }
    if (!node.textContent.trim() || node.__uiWord) {
      node.textContent = word;
      node.__uiWord = true;
    }
  }

  function hidePop(pop) {
    try { pop.hidePopover(); } catch (e) { /* not open */ }
  }

  /* ---- What is open on top of the page ---------------------------------- */

  // Parts that put something over the page (a picture viewer, a window on a phone) say so here,
  // so one place knows what Escape and Back should close, and an app that locks can close it all.
  var openLayers = [];

  // pushLayer({ node, close }) returns a function that takes the entry off again.
  function pushLayer(entry) {
    openLayers.push(entry);
    return function () {
      var i = openLayers.indexOf(entry);
      if (i >= 0) openLayers.splice(i, 1);
    };
  }

  // Closes everything above the page, newest first: registered layers, dialogs, popovers.
  // Call it before an app draws its own lock screen: a dialog in the browser's top layer
  // shows above any z-index.
  function closeLayers() {
    openLayers.slice().reverse().forEach(function (entry) {
      try { entry.close(); } catch (e) { global.console.error('UIComponents: closing a layer failed', e); }
    });
    openLayers = [];
    var pops = doc.querySelectorAll('[popover]:not(.ui-toasts)');
    for (var p = 0; p < pops.length; p++) hidePop(pops[p]);
    var boxes = doc.querySelectorAll('dialog[open]');
    for (var i = boxes.length - 1; i >= 0; i--) boxes[i].close('cancel');
  }

  // Is a dialog, menu or registered layer open? Escape belongs to that one first.
  function layerOpen(except) {
    if (openLayers.some(function (entry) { return entry.node !== except; })) return true;
    if (doc.querySelector('dialog[open]')) return true;
    var pops = doc.querySelectorAll('.ui-menu[popover], .ui-popover[popover]');
    for (var i = 0; i < pops.length; i++) {
      try { if (pops[i].matches(':popover-open')) return true; } catch (e) { return false; }
    }
    return false;
  }

  // announce(message[, node]): `node` (optional) is where the message comes from, so a
  // message from inside a modal dialog is spoken from inside it.
  function announce(message, node) {
    if (!message) return;
    var host = layer(node);
    var region;
    if (host === doc.body) {
      if (!live || !live.isConnected) {
        live = liveNode();
        doc.body.appendChild(live);
      }
      region = live;
    } else {
      region = host.querySelector('[data-ui-live]');
      if (!region) {
        region = liveNode();
        host.appendChild(region);
      }
    }
    region.textContent = '';
    global.clearTimeout(liveTimer);
    // A region that has just been added is not yet watched by every screen reader: give
    // it time before the words go in, and never add and fill it in one step.
    var fresh = !region.__uiSeen;
    region.__uiSeen = true;
    liveTimer = global.setTimeout(function () { region.textContent = String(message); }, fresh ? 250 : 30);
  }

  // The page's live region, added once and kept, so the first message is heard too.
  function ensureLive() {
    if (!doc.body) return;
    if (!live || !live.isConnected) {
      live = liveNode();
      doc.body.appendChild(live);
    }
    if (!live.__uiSeen) global.setTimeout(function () { live.__uiSeen = true; }, 250);
  }

  /*@piece dialogs*/
  /* ---- Dialogs ---------------------------------------------------------- */

  // Whether a pointer event on a dialog element fell on its backdrop.
  function onBackdrop(d, e) {
    var r = d.getBoundingClientRect();
    return e.target === d && (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom);
  }

  // <dialog closedby="any">, for the browsers that do not know it yet: a press that begins and ends
  // beside the dialog closes it.
  if (global.HTMLDialogElement && !('closedBy' in global.HTMLDialogElement.prototype)) {
    var beside = null;
    doc.addEventListener('pointerdown', function (e) {
      var d = e.target && e.target.matches && e.target.matches('dialog[open][closedby="any"]') ? e.target : null;
      beside = d && onBackdrop(d, e) ? d : null;
    });
    doc.addEventListener('click', function (e) {
      if (beside && e.target === beside && onBackdrop(beside, e)) { if (beside.requestClose) beside.requestClose(); else beside.close(); }
      beside = null;
    });
  }

  // One modal at a time; each call resolves with the result of its own dialog.
  function modal(kind, arg) {
    var o = options(arg);
    var id = 'ui-dialog-' + (++uid);
    return new Promise(function (resolve) {
      var dialog = el('dialog', 'ui-dialog');
      var form = el('form');
      form.method = 'dialog';
      if (o.title) {
        var h = el('h2', 'ui-dialog__title', o.title);
        h.id = id + '-title';
        dialog.setAttribute('aria-labelledby', h.id);
        form.appendChild(h);
      } else if (o.message && !o.label && kind !== 'prompt') {
        // No title: the question itself is the name, in the reader's language already.
        dialog.setAttribute('aria-labelledby', id + '-body');
      } else {
        dialog.setAttribute('aria-label', o.label || t(kind === 'confirm' ? 'confirm' : kind === 'prompt' ? 'input' : 'message'));
      }
      var body = el('div', 'ui-dialog__body');
      body.id = id + '-body';
      if (o.message) body.appendChild(el('p', null, o.message));
      if (dialog.getAttribute('aria-labelledby') !== body.id) dialog.setAttribute('aria-describedby', body.id);
      var input = null;
      if (kind === 'prompt') {
        input = el('input', 'ui-input');
        input.type = o.type || 'text';
        input.value = o.value == null ? '' : String(o.value);
        if (o.placeholder) input.placeholder = o.placeholder;
        input.setAttribute('aria-label', o.label || o.title || o.message || t('value'));
        body.appendChild(input);
      }
      form.appendChild(body);

      var actions = el('div', 'ui-dialog__actions');
      if (kind !== 'alert') {
        var cancel = el('button', 'ui-btn', o.cancelLabel || t('cancel', doc.activeElement));
        cancel.value = 'cancel';
        actions.appendChild(cancel);
      }
      var ok = el('button', 'ui-btn ' + (o.danger ? 'ui-btn--danger' : 'ui-btn--primary'),
                  o.confirmLabel || t('ok', doc.activeElement));
      ok.value = 'ok';
      actions.appendChild(ok);
      form.appendChild(actions);
      dialog.appendChild(form);
      var dialogLive = liveNode();  // so a message while it is open is spoken from inside it
      dialog.appendChild(dialogLive);
      global.setTimeout(function () { dialogLive.__uiSeen = true; }, 250);

      var previous = doc.activeElement;
      dialog.addEventListener('close', function () {
        var accepted = dialog.returnValue === 'ok';
  /*@piece toasts*/
        rescueRegion(dialog);
  /*@end*/
        dialog.remove();
        if (previous && typeof previous.focus === 'function') {
          try { previous.focus(); } catch (e) { /* element gone */ }
        }
        if (kind === 'confirm') resolve(accepted);
        else if (kind === 'prompt') resolve(accepted ? input.value : null);
        else resolve();
      });
      // Enter in the prompt's field submits as OK, except the Enter that commits an IME
      // composition (Japanese, Chinese, Korean input), which must not close the dialog.
      if (input) {
        input.addEventListener('keydown', function (e) {
          if (e.key === 'Enter' && !e.isComposing && e.keyCode !== 229) { e.preventDefault(); dialog.close('ok'); }
        });
      }
      // dismissable: a press outside answers as Cancel does. Both ends of the press must be
      // outside, so a selection dragged out of the field does not throw the text away.
      if (o.dismissable) {
        var pressed = false;
        dialog.addEventListener('pointerdown', function (e) { pressed = onBackdrop(dialog, e); });
        dialog.addEventListener('click', function (e) { if (pressed && onBackdrop(dialog, e)) dialog.close('cancel'); });
      }
      doc.body.appendChild(dialog);
      dialog.returnValue = '';
      dialog.showModal();
      (input || (kind === 'alert' ? ok : (o.danger ? actions.firstChild : ok))).focus();
      if (input) input.select();
    });
  }
  /*@end*/

  /*@piece toasts*/
  /* ---- Toasts ----------------------------------------------------------- */

  // The region is a manual popover, so it sits in the top layer: above the page and
  // above an open modal dialog. While a modal is open the region lives inside it (the
  // rest of the page is inert there, and a toast's buttons must still work); when that
  // dialog closes it moves back.
  var region = null;
  var log = [];
  var LOG_MAX = 50;
  var KIND_ICON = { info: 'info', success: 'circle-check', warning: 'triangle-alert', danger: 'circle-x' };
  var canPopover = typeof global.HTMLElement === 'function' && Object.prototype.hasOwnProperty.call(global.HTMLElement.prototype, 'popover');

  function showRegion() {
    if (!canPopover || !region.isConnected) return;
    try {
      if (region.matches(':popover-open')) region.hidePopover();
      region.showPopover();
    } catch (e) { /* not in a document */ }
  }

  // A dialog drawn as a bottom sheet (its bottom edge on the viewport's) has its buttons
  // where toasts go: the toasts move to the top edge while it is open.
  // Layout box, not the painted one: the sheet may still be sliding in (or overshooting on
  // its spring) when the first toast comes.
  function isSheet(d) {
    if (!d || d === doc.body || typeof d.offsetHeight !== 'number') return false;
    return d.offsetHeight > 0 && d.offsetTop + d.offsetHeight >= doc.documentElement.clientHeight - 2;
  }

  // A bar at the bottom of the page (.ui-tabbar, or what is marked data-ui-bottom, such as a
  // composer) keeps its place: toasts stand above it, also when it comes, goes or grows meanwhile.
  var bars = null;
  function lift() {
    var high = doc.documentElement.clientHeight, up = 0;
    if (region.parentNode === doc.body) {
      Array.prototype.forEach.call(doc.querySelectorAll('.ui-tabbar, [data-ui-bottom]'), function (bar) {
        var r = bar.getBoundingClientRect();
        if (r.height && r.top < high && r.bottom > high - 32) up = Math.max(up, high - r.top);
      });
    }
    region.style.setProperty('--ui-toasts-lift', Math.round(up) + 'px');
  }
  function watchBars(on) {
    if (bars) { bars.disconnect(); bars = null; global.removeEventListener('resize', lift); }
    if (!on) return;
    lift();
    global.addEventListener('resize', lift);
    if (!global.ResizeObserver) return;
    bars = new global.ResizeObserver(lift);
    Array.prototype.forEach.call(doc.querySelectorAll('.ui-tabbar, [data-ui-bottom]'), function (bar) { bars.observe(bar); });
  }

  function placeRegion(host) {
    if (region.parentNode !== host) host.appendChild(region);
    if (isSheet(host)) region.setAttribute('data-ui-at', 'top'); else region.removeAttribute('data-ui-at');
    lift();
    showRegion();
  }

  function toastRegion() {
    if (!region || !region.isConnected) {
      region = el('div', 'ui-toasts');
      // Not a live region: it appears, hides and moves between dialogs, and a live region
      // that appears with its text is often not read. toast() speaks through announce().
      region.setAttribute('role', 'region');
      name(region, 'notifications');
      if (canPopover) region.setAttribute('popover', 'manual');
    }
    var stale = region.parentNode && region.parentNode.closest && region.parentNode.closest('dialog:not([open])');
    if (stale) rescueRegion(stale);
    var host = layer(null);
    // A modal opened after the region was shown is above it: show it again on top.
    if (region.parentNode !== host || host !== doc.body) placeRegion(host);
    else if (canPopover && !region.matches(':popover-open')) showRegion();
    return region;
  }

  // Move the region out of dialog `d` (closing, or about to be removed) to the next
  // open modal or to <body>.
  function rescueRegion(d) {
    if (!region || !d || !d.contains || !d.contains(region)) return;
    var next = doc.body;
    var open = doc.querySelectorAll('dialog[open]');
    for (var i = open.length - 1; i >= 0; i--) {
      var m = false;
      try { m = open[i] !== d && open[i].matches(':modal'); } catch (err) { m = false; }
      if (m) { next = open[i]; break; }
    }
    placeRegion(next);
  }
  doc.addEventListener('close', function (e) { rescueRegion(e.target); }, true);
  // A modal opened while a toast is showing would cover it and make it inert: bring it along.
  doc.addEventListener('toggle', function (e) {
    var d = e.target;
    if (e.newState !== 'open' || !d || d.tagName !== 'DIALOG' || !region || !region.firstElementChild) return;
    var host = layer(null);
    if (host === d && region.parentNode !== d) placeRegion(d);
  }, true);

  // The longest transition on a node, in ms (0 under reduced motion).
  function exitTime(node) {
    var cs = global.getComputedStyle ? global.getComputedStyle(node) : null;
    if (!cs) return 0;
    return Math.max.apply(null, String(cs.transitionDuration || '0s').split(',').map(function (v) {
      v = v.trim();
      return /ms$/.test(v) ? parseFloat(v) : parseFloat(v) * 1000;
    }).concat([0])) || 0;
  }

  function dismissToast(node) {
    if (!node || node.__uiGone) return;
    node.__uiGone = true;
    global.clearTimeout(node.__uiTimer);
    var wasFocused = node.contains(doc.activeElement);
    node.setAttribute('data-leaving', '');
    var wait = exitTime(node);
    function done() {
      node.remove();
      if (wasFocused && node.__uiReturn && node.__uiReturn.isConnected) {
        try { node.__uiReturn.focus(); } catch (e) { /* gone */ }
      }
      if (region && !region.firstElementChild) watchBars(false);
      if (region && !region.firstElementChild && canPopover) {
        try { region.hidePopover(); } catch (e) { /* already hidden */ }
      }
    }
    if (wait > 0) global.setTimeout(done, wait + 30); else done();
  }

  // toast(message[, { kind, timeout, action: { label, onClick }, close }])
  //   kind     info | success | warning | danger: a coloured edge and an icon
  //   timeout  ms before it goes (4000; 0, the default with an action, keeps it until it is
  //            acted on or closed, so a keyboard or switch user can reach the button in time)
  //   action   one button (Undo, Retry, View); clicking it runs onClick and closes the toast
  //   close    false leaves out the close button
  // The timer waits while the pointer is over the toast or focus is in it. Every toast is
  // kept in toastLog() and spoken through the page's live region. Returns the node;
  // UIComponents.dismissToast(node) closes it early.
  function toast(message, opts) {
    var o = opts || {};
    var host = toastRegion();
    var kinds = { info: 1, success: 1, warning: 1, danger: 1 };
    var kind = kinds[o.kind] ? o.kind : '';
    var node = el('div', 'ui-toast' + (kind ? ' ui-toast--' + kind : ''));
    if (kind) node.appendChild(icon(KIND_ICON[kind]));
    node.appendChild(el('span', 'ui-toast__text', message));
    var action = o.action && o.action.label ? o.action : null;
    if (action) {
      var act = el('button', 'ui-toast__action', action.label);
      act.type = 'button';
      act.addEventListener('click', function () {
        if (typeof action.onClick === 'function') action.onClick();
        dismissToast(node);
      });
      node.appendChild(act);
    }
    if (o.close !== false) {
      var x = el('button', 'ui-toast__close');
      x.type = 'button';
      x.__uiNamed = t('dismiss', host);
      x.setAttribute('aria-label', x.__uiNamed);
      x.addEventListener('click', function () { dismissToast(node); });
      node.appendChild(x);
    }
    node.__uiReturn = doc.activeElement;
    host.appendChild(node);
    watchBars(true);
    announce(String(message == null ? '' : message) + (action ? ' ' + action.label : ''), host);
    var entry = { message: String(message == null ? '' : message), kind: kind || 'info', time: Date.now() };
    log.push(entry);
    if (log.length > LOG_MAX) log.shift();
    try { doc.dispatchEvent(new global.CustomEvent('ui-toast', { detail: entry })); } catch (e) { /* old browser */ }

    var timeout = o.timeout == null ? (action ? 0 : 4000) : o.timeout;
    if (timeout > 0) {
      var left = timeout;
      var started = 0;
      var held = 0;  // pointer and focus each hold it
      var run = function () {
        started = Date.now();
        node.__uiTimer = global.setTimeout(function () { dismissToast(node); }, left);
      };
      var hold = function () {
        if (held++ === 0) { global.clearTimeout(node.__uiTimer); left = Math.max(1000, left - (Date.now() - started)); }
      };
      var release = function () { if (held > 0 && --held === 0) run(); };
      node.addEventListener('pointerenter', hold);
      node.addEventListener('pointerleave', release);
      node.addEventListener('focusin', function (e) { if (!e.relatedTarget || !node.contains(e.relatedTarget)) hold(); });
      node.addEventListener('focusout', function (e) { if (!e.relatedTarget || !node.contains(e.relatedTarget)) release(); });
      run();
    }
    return node;
  }

  function toastLog() { return log.map(function (e) { return { message: e.message, kind: e.kind, time: e.time }; }); }
  /*@end*/

  /*@piece copy*/
  /* ---- Copy to clipboard ------------------------------------------------ */

  var COPY_BUTTON = '[data-ui-copy], .ui-copy__button, .ui-codeblock__button';

  // The element whose text a copy button copies.
  function copySource(node) {
    var spec = node.getAttribute && node.getAttribute('data-ui-copy');
    if (spec && spec !== 'true' && spec !== '') {
      var named = null;
      try { named = doc.querySelector(spec); } catch (e) { named = null; }  // not a valid selector
      if (named) return named;
    }
    var field = node.closest && node.closest('.ui-copy');
    if (field && node.matches && node.matches(COPY_BUTTON)) return field.querySelector('.ui-copy__value') || field;
    var block = node.closest && node.closest('.ui-codeblock');
    if (block && node.matches && node.matches(COPY_BUTTON)) return block.querySelector('pre') || block;
    return node;
  }

  function textOf(source) {
    if (typeof source === 'string') return source;
    if (source && source.matches && source.matches('input, textarea, select')) return source.value;
    return source ? source.textContent : '';
  }

  // execCommand fallback for pages that are not a secure context (plain http on a
  // LAN address), where navigator.clipboard does not exist.
  function legacyCopy(text, node) {
    var area = el('textarea');
    area.value = text;
    area.setAttribute('readonly', '');
    area.setAttribute('aria-hidden', 'true');
    hide(area, true);
    var previous = doc.activeElement;
    layer(node).appendChild(area);  // inside an open modal, or it cannot be selected
    var ok = false;
    try {
      area.select();
      area.setSelectionRange(0, text.length);
      ok = !!doc.execCommand('copy');
    } catch (e) { ok = false; }
    area.remove();
    if (previous && typeof previous.focus === 'function') {
      try { previous.focus(); } catch (e) { /* element gone */ }
    }
    return ok;
  }

  function writeClipboard(text, node) {
    var nav = global.navigator;
    if (nav && nav.clipboard && typeof nav.clipboard.writeText === 'function' && global.isSecureContext !== false) {
      return nav.clipboard.writeText(text).then(function () { return true; }, function () { return legacyCopy(text, node); });
    }
    return Promise.resolve(legacyCopy(text, node));
  }

  // The text node that holds a button's word, so feedback swaps the word and leaves an
  // icon beside it alone; null for an icon-only button.
  function labelText(button) {
    var walker = doc.createTreeWalker(button, 4 /* NodeFilter.SHOW_TEXT */);
    var found = null;
    var node;
    while ((node = walker.nextNode())) {
      if (node.nodeValue.trim() && !(node.parentElement && node.parentElement.closest('svg'))) found = node;
    }
    return found;
  }

  function copyFeedback(button, ok) {
    if (!button || !button.matches || !button.matches('button, [role="button"]')) return;
    var word = ok ? t('copied', button) : t('copyFailed', button);
    var label = button.__uiCopyNode || labelText(button);
    if (label && button.__uiCopyLabel === undefined) {
      button.__uiCopyNode = label;
      button.__uiCopyLabel = label.nodeValue;
    }
    button.setAttribute('data-copied', ok ? 'true' : 'failed');
    if (label) label.nodeValue = word;
    announce(word, button);
    global.clearTimeout(button.__uiCopyTimer);
    button.__uiCopyTimer = global.setTimeout(function () {
      button.removeAttribute('data-copied');
      if (button.__uiCopyNode) button.__uiCopyNode.nodeValue = button.__uiCopyLabel;
      button.__uiCopyNode = undefined;
      button.__uiCopyLabel = undefined;
    }, 1800);
  }

  // copy(element | string): copies text, resolves true on success. For a copy
  // button, a .ui-copy or a .ui-codeblock it finds the text itself; an input or
  // textarea copies its value, any other element its text.
  function copy(target) {
    var button = target && target.matches && target.matches(COPY_BUTTON) ? target : null;
    if (!button && target && target.querySelector) button = target.querySelector(COPY_BUTTON);
    var source = typeof target === 'string' ? target : copySource(target);
    var text = textOf(source);
    return writeClipboard(text, button || (typeof target === 'string' ? null : target)).then(function (ok) {
      copyFeedback(button, ok);
      return ok;
    });
  }
  /*@end*/

  /*@piece fields*/
  /* ---- Inline field validation ------------------------------------------ */

  function controlOf(field) {
    if (!field) return null;
    if (field.matches && field.matches('input, select, textarea')) return field;
    return field.querySelector ? field.querySelector('input, select, textarea') : null;
  }

  function tokens(value) {
    return (value || '').split(/\s+/).filter(Boolean);
  }

  // validate(field, message[, { focus, announce }])
  //   message set:   aria-invalid="true", a .ui-error element after the control that
  //                  aria-describedby points at, and the message announced politely.
  //   message empty: all of that removed.
  // Returns the .ui-error element, or null when cleared.
  function validate(field, message, opts) {
    var o = opts || {};
    var control = controlOf(field);
    if (!control) return null;
    if (!control.id) control.id = 'ui-field-' + (++uid);
    var errId = control.id + '-error';
    var existing = doc.getElementById(errId);
    var describedby = tokens(control.getAttribute('aria-describedby'));
    if (!message) {
      control.removeAttribute('aria-invalid');
      if (existing) existing.remove();
      describedby = describedby.filter(function (id) { return id !== errId; });
      if (describedby.length) control.setAttribute('aria-describedby', describedby.join(' '));
      else control.removeAttribute('aria-describedby');
      return null;
    }
    var host = control.closest('.ui-field, .ui-setting__control') || control.parentNode;
    var err = existing;
    if (!err) {
      err = el('span', 'ui-error');
      err.id = errId;
      host.appendChild(err);
    }
    var changed = err.textContent !== String(message);
    err.textContent = String(message);
    control.setAttribute('aria-invalid', 'true');
    if (describedby.indexOf(errId) < 0) describedby.push(errId);
    control.setAttribute('aria-describedby', describedby.join(' '));
    if (changed && o.announce !== false) announce(message, control);
    if (o.focus && typeof control.focus === 'function') control.focus();
    return err;
  }
  /*@end*/

  /*@piece settings*/
  /* ---- Settings rows ---------------------------------------------------- */

  function readValue(control) {
    if (control.type === 'checkbox' || control.type === 'radio') return control.checked ? 'true' : 'false';
    return String(control.value);
  }

  function writeValue(control, value) {
    if (control.type === 'checkbox' || control.type === 'radio') control.checked = String(value) === 'true';
    else control.value = value == null ? '' : String(value);
  }

  // Put the string table's words into the empty parts of a row: the level marker,
  // the "set by environment" badge and the reset button (with a name of its own, so
  // twenty of them are not twenty identical buttons). Parts the app filled stay.
  // Put a word from the table in an empty element. An element that holds only an icon
  // keeps it: the word becomes its accessible name instead. A name only counts on an
  // element with a role, so a bare span or div that has none gets role="img".
  function words(row) {
    var label = row.querySelector('.ui-setting__label');
    var name = label ? (label.getAttribute('data-ui-name') ||
      (label.querySelector('label') || label).textContent.trim()) : '';
    fill(row.querySelector('.ui-setting__level'), row.getAttribute('data-level') === 'advanced' ? 'advanced' : 'basic');
    fill(row.querySelector('.ui-setting__env'), 'setByEnv');
    var reset = row.querySelector('.ui-setting__reset');
    if (reset) {
      fill(reset, 'reset');
      var iconOnly = reset.__uiWord && !reset.textContent.trim();  // fill() named it; name it fully
      if (!reset.hasAttribute('aria-label') || reset.__uiAutoLabel || iconOnly) {
        reset.setAttribute('aria-label', t('resetNamed', reset, { name: name }));
        reset.__uiAutoLabel = true;
      }
    }
  }

  // setting(row[, { default, onReset }])
  //   Wires a .ui-setting row: the reset button shows only while the control differs
  //   from its default (opts.default, else the row's data-default), clicking it
  //   restores the default and fires input and change; empty badges and the reset
  //   button get their words from the string table; a row with data-source="env"
  //   disables its control, because the environment owns that value.
  // Returns { update(), destroy() }. Calling it again for a row (init() wires every row
  // on load) replaces the earlier wiring instead of adding a second set of handlers.
  function setting(row, opts) {
    var o = opts || {};
    if (row.__uiSetting && typeof row.__uiSetting.destroy === 'function') row.__uiSetting.destroy();
    var control = row.querySelector('.ui-setting__control input, .ui-setting__control select, .ui-setting__control textarea');
    var reset = row.querySelector('.ui-setting__reset');

    words(row);
    var env = row.getAttribute('data-source') === 'env';
    if (env && control) control.disabled = true;

    function defaultValue() {
      if (Object.prototype.hasOwnProperty.call(o, 'default')) return o.default;
      return row.getAttribute('data-default');
    }

    function update() {
      var d = defaultValue();
      var modified = !!control && d !== null && d !== undefined && readValue(control) !== String(d);
      if (modified) row.setAttribute('data-modified', ''); else row.removeAttribute('data-modified');
      if (reset) reset.hidden = !modified || env || (control && control.disabled);
    }

    function onReset(e) {
      e.preventDefault();
      var d = defaultValue();
      if (!control || d === null || d === undefined) return;
      writeValue(control, d);
      fire(control, 'input');
      fire(control, 'change');
      if (typeof o.onReset === 'function') o.onReset(control, row);
      update();
      if (typeof control.focus === 'function') control.focus();
    }

    if (control) {
      control.addEventListener('input', update);
      control.addEventListener('change', update);
    }
    if (reset) reset.addEventListener('click', onReset);
    update();
    var controller = {
      update: update,
      destroy: function () {
        if (control) { control.removeEventListener('input', update); control.removeEventListener('change', update); }
        if (reset) reset.removeEventListener('click', onReset);
        if (row.__uiSetting === controller) row.__uiSetting = null;
      }
    };
    row.__uiSetting = controller;
    return controller;
  }

  // settingState(row, 'saving' | 'saved' | 'error' | null[, message])
  //   Says beside the control what happened to a choice that saves as it is made. 'saved'
  //   goes away by itself; 'error' stays until the next call and marks the control invalid.
  //   Say in the message what went wrong and what to do.
  function settingState(row, state, message) {
    var host = row.querySelector('.ui-setting__control') || row;
    var note = host.querySelector('.ui-setting__status');
    if (!note) {
      note = el('span', 'ui-setting__status');
      host.appendChild(note);
    }
    global.clearTimeout(note.__uiTimer);
    var control = host.querySelector('input, select, textarea');
    var invalid = state === 'error';
    if (control && (invalid || note.__uiInvalid)) {
      // A mark that validate() made is not this function's to remove.
      var own = !(control.id && doc.getElementById(control.id + '-error'));
      if (invalid) control.setAttribute('aria-invalid', 'true'); else if (own) control.removeAttribute('aria-invalid');
      note.id = note.id || 'ui-status-' + (++uid);
      var ids = tokens(control.getAttribute('aria-describedby')).filter(function (id) { return id !== note.id; });
      if (invalid) ids.push(note.id);
      if (ids.length) control.setAttribute('aria-describedby', ids.join(' ')); else control.removeAttribute('aria-describedby');
    }
    note.__uiInvalid = invalid;
    var keys = { saving: 'saving', saved: 'saved', error: 'notSaved' };
    var word = state && keys[state] ? String(message || t(keys[state], row)) : '';
    note.textContent = word;
    if (word) note.setAttribute('data-state', state); else note.removeAttribute('data-state');
    if (word && state !== 'saving') announce(word, row);
    if (state === 'saved') note.__uiTimer = global.setTimeout(function () { settingState(row, null); }, 2500);
    return note;
  }

  function fold(text) {
    text = String(text || '').toLowerCase();
    return text.normalize ? text.normalize('NFKD').replace(/[\u0300-\u036f]/g, '') : text;
  }

  // settingsPage(root[, { hash, onShow }])
  //   Runs a .ui-settings-page: one section at a time, a search over every row, and on a
  //   narrow page the list first and a Back button. The section is kept in the address
  //   (#general) unless hash is false. A row is found by its label, description, choices,
  //   group and section names, and by the words in data-keywords. Mark anything else that
  //   should be found with data-ui-search-item.
  // Returns { show(id), search(text), current(), destroy() }.
  function settingsPage(root, opts) {
    var o = opts || {};
    if (root.__uiSettingsPage) root.__uiSettingsPage.destroy();
    var side = root.querySelector('.ui-settings-page__side') || root;
    var main = root.querySelector('.ui-settings-page__main') || root;
    var input = side.querySelector('.ui-search > .ui-input');
    var hash = o.hash !== undefined ? o.hash : root.getAttribute('data-hash') !== 'off';
    var none = null;
    var opened = [];   // drop-downs the search opened, to close again
    var countTimer = null;
    var home = null;   // the section an address without one stands for

    function panes() { return [].slice.call(main.querySelectorAll('.ui-settings-pane[id]')); }
    function linkOf(id) {
      return links().filter(function (a) { return target(a) === id; })[0] || null;
    }
    function links() { return [].slice.call(side.querySelectorAll('.ui-nav__item')); }
    function target(a) { return a.getAttribute('data-pane') || (a.getAttribute('href') || '').replace(/^[^#]*#/, ''); }
    function current() {
      var p = main.querySelector('.ui-settings-pane[data-current]');
      return p ? p.id : null;
    }
    // Which section an id is, or is in: a link to one setting opens its section.
    function paneFor(id) {
      var node = id ? doc.getElementById(id) : null;
      var pane = node && main.contains(node) ? node.closest('.ui-settings-pane[id]') : null;
      return pane ? { pane: pane, node: node } : null;
    }

    // `open` false: on a narrow page stay on the list.
    function select(id, open) {
      var hit = paneFor(id);
      if (!hit) return null;
      var was = current();
      panes().forEach(function (p) {
        if (p === hit.pane) p.setAttribute('data-current', ''); else p.removeAttribute('data-current');
      });
      links().forEach(function (a) {
        if (target(a) === hit.pane.id) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current');
      });
      if (open) root.setAttribute('data-open', ''); else root.removeAttribute('data-open');
      if (was !== hit.pane.id && typeof o.onShow === 'function') o.onShow(hit.pane.id, hit.pane);
      return hit;
    }

    function show(id, how) {
      var h = how || {};
      if (input && input.value) { input.value = ''; search(''); }
      var hit = select(id, true);
      if (!hit) return false;
      var inside = hit.node !== hit.pane;
      if (inside) {
        for (var d = hit.node.closest('details'); d && main.contains(d); d = d.parentNode.closest('details')) d.open = true;
      }
      if (hash && h.history !== false && decode(global.location.hash.slice(1)) !== id) goTo('#' + id);
      if (h.focus !== false) {
        var title = hit.pane.querySelector('.ui-settings-pane__title');
        var goal = inside ? hit.node : title;
        if (goal) {
          if (!/^(INPUT|SELECT|TEXTAREA|BUTTON|A)$/.test(goal.tagName) && !goal.hasAttribute('tabindex')) goal.setAttribute('tabindex', '-1');
          goal.focus({ preventScroll: true });
        }
        if (inside) hit.node.scrollIntoView({ block: 'center' });
        else if (above(hit.pane)) hit.pane.scrollIntoView({ block: 'start' });
        else (title || hit.pane).scrollIntoView({ block: 'nearest' });
      }
      return true;
    }

    // The whole address, so a <base href> does not send it to another page.
    function goTo(part) {
      try { global.history.pushState(null, '', global.location.pathname + global.location.search + part); } catch (e) { /* a sandboxed page */ }
    }
    // Is the start of `node` scrolled out of sight, on the page or in the box that scrolls?
    function above(node) {
      var top = 0;
      for (var p = node.parentElement; p && p !== doc.body; p = p.parentElement) {
        if (/auto|scroll/.test(global.getComputedStyle(p).overflowY)) { top = Math.max(0, p.getBoundingClientRect().top); break; }
      }
      return node.getBoundingClientRect().top < top;
    }

    function back() {
      var a = linkOf(current());
      root.removeAttribute('data-open');
      if (hash && global.location.hash) goTo('');
      if (a) a.focus();
    }

    var ROWS = '.ui-setting, [data-ui-search-item]';
    function textOf(node, sel) {
      var n = node && node.querySelector(sel);
      return n ? n.textContent : '';
    }
    // What a row says, without the words of its own buttons and of rows inside it.
    var ASIDE = '.ui-setting__reset, .ui-setting__status, script, style';
    function ownText(row) {
      var parts = [];
      (function walk(node) {
        for (var n = node.firstChild; n; n = n.nextSibling) {
          if (n.nodeType === 3) parts.push(n.nodeValue);
          else if (n.nodeType === 1 && !n.matches(ASIDE) && !n.matches(ROWS)) walk(n);
        }
      })(row);
      return parts.join(' ').replace(/\s+/g, ' ');
    }
    function haystack(row) {
      var group = row.closest('.ui-settings-group'), pane = row.closest('.ui-settings-pane');
      var words = [row.getAttribute('data-keywords'), ownText(row),
        textOf(group, '.ui-settings-group__title'), textOf(pane, '.ui-settings-pane__title')];
      [].forEach.call(row.querySelectorAll('[aria-label], [placeholder]'), function (n) {
        if (n.closest(ASIDE) || n.closest(ROWS) !== row) return;
        words.push(n.getAttribute('aria-label'), n.getAttribute('placeholder'));
      });
      return fold(words.join(' '));
    }
    function miss(node, on) { if (on) node.setAttribute('data-ui-miss', ''); else node.removeAttribute('data-ui-miss'); }

    function search(text) {
      var wanted = fold(text).split(/\s+/).filter(Boolean);
      global.clearTimeout(countTimer);
      [].forEach.call(root.querySelectorAll('[data-ui-miss]'), function (n) { n.removeAttribute('data-ui-miss'); });
      if (!wanted.length) {
        root.removeAttribute('data-searching');
        opened.forEach(function (d) { d.node.open = false; });
        opened.forEach(function (d) { if (d.name) d.node.setAttribute('name', d.name); });
        opened = [];
        if (none) none.hidden = true;
        return 0;
      }
      root.setAttribute('data-searching', '');
      var found = 0;
      function says(words) { return wanted.every(function (w) { return words.indexOf(w) >= 0; }); }
      panes().forEach(function (pane) {
        var rows = [].filter.call(pane.querySelectorAll(ROWS), function (row) {
          return !row.hidden && !(row.closest('[hidden]') && pane.contains(row.closest('[hidden]')));
        });
        var hits = rows.filter(function (row) {
          var own = haystack(row);
          if (says(own)) return true;
          // "advanced timeout": one word from the row, the other from the drop-down it is in.
          var d = row.closest('details');
          return !!d && wanted.some(function (w) { return own.indexOf(w) >= 0; }) && says(own + ' ' + fold(textOf(d, 'summary')));
        });
        // A drop-down's own line says what is in it: when only that line matches, all of it does.
        [].forEach.call(pane.querySelectorAll('details'), function (d) {
          if (hits.some(function (h) { return d.contains(h); }) || !says(fold(textOf(d, 'summary')))) return;
          rows.forEach(function (row) { if (d.contains(row) && hits.indexOf(row) < 0) hits.push(row); });
        });
        found += hits.length;
        function holds(node) { return hits.some(function (h) { return node.contains(h); }); }
        rows.forEach(function (row) {
          miss(row, !holds(row) && !hits.some(function (h) { return h.contains(row); }));
        });
        // Changes that are not saved yet stay in sight, whatever is searched for.
        var pending = [].slice.call(pane.querySelectorAll('.ui-savebar:not([hidden])'));
        // Everything on the way down to a match stays; the rest of the section steps aside.
        (function trim(node) {
          [].forEach.call(node.children, function (child) {
            if (hits.indexOf(child) >= 0 || (child.matches(ROWS) && !holds(child))) return;
            if (child.matches('.ui-settings-pane__head, .ui-settings-group__title, .ui-savebar, summary')) return;
            var inside = holds(child);
            var keep = inside || pending.some(function (b) { return child.contains(b); });
            miss(child, !keep);
            if (!keep) return;
            if (inside && child.tagName === 'DETAILS' && !child.open) {
              // Drop-downs that share a name close each other: not while they hold matches.
              opened.push({ node: child, name: child.getAttribute('name') });
              child.removeAttribute('name');
              child.open = true;
            }
            trim(child);
          });
        })(pane);
        miss(pane, !hits.length && !pending.length);
        var a = linkOf(pane.id);
        if (a) miss(a, !hits.length);
      });
      if (!none) {
        none = el('p', 'ui-settings-page__none');
        main.insertBefore(none, main.firstChild);
      }
      none.hidden = found > 0;
      none.textContent = found ? '' : t('settingsNone', root, { query: String(text).trim() });
      countTimer = global.setTimeout(function () {
        announce(found ? t('settingsFound', root, { count: formatNumber(found) }) : none.textContent, root);
      }, 500);
      return found;
    }

    function onInput() { search(input.value); }
    function onKey(e) {
      if (e.key === 'Escape' && input.value && !e.isComposing) { e.preventDefault(); e.stopPropagation(); input.value = ''; search(''); }
    }
    function onClick(e) {
      if (e.defaultPrevented || e.button || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || !e.target.closest) return;
      var a = e.target.closest('.ui-nav__item');
      if (a && side.contains(a) && paneFor(target(a))) { e.preventDefault(); show(target(a)); return; }
      if (e.target.closest('.ui-settings-pane__back')) back();
      var shut = e.target.closest('.ui-settings-page__close');
      if (shut && root.contains(shut)) close();
    }
    // The close button says what it does to the eye as well: a name alone is for a screen reader.
    function closers() {
      var all = [].slice.call(root.querySelectorAll('.ui-settings-page__close'));
      if (o.close && all.indexOf(o.close) < 0) all.push(o.close);
      return all;
    }
    function nameClosers() {
      closers().forEach(function (b) {
        name(b, 'closeSettings');
        if (!b.title || b.title === b.__uiTip) { b.__uiTip = t('closeSettings', b); b.title = b.__uiTip; }
      });
    }
    // Close settings. What is not saved stays in its fields, so nothing is lost by closing: the
    // app takes the page away (onClose, or the event), a page inside a <dialog> closes with it.
    function close() {
      var go = new global.CustomEvent('ui-settings-close', { bubbles: true, cancelable: true });
      if (!root.dispatchEvent(go)) return;
      if (o.onClose) { o.onClose(); return; }
      var box = root.closest('dialog');
      if (box && box.open) box.close();
    }
    function onHash() {
      var id = decode(global.location.hash.slice(1));
      if (paneFor(id)) { show(id, { history: false }); return; }
      if (id) return;
      var from = linkOf(current()), held = main.contains(doc.activeElement);
      select(home, false);
      // Back to the list on a narrow page: the focus goes to the line it came from.
      if (held && from && !main.getClientRects().length) from.focus();
    }
    // Someone at work in a section stays in it when the window gets narrow.
    function onFocus() { if (!root.hasAttribute('data-searching')) root.setAttribute('data-open', ''); }
    function decode(s) { try { return decodeURIComponent(s); } catch (e) { return s; } }

    [].forEach.call(main.querySelectorAll('.ui-settings-pane__back'), function (b) { name(b, 'back'); });
    nameClosers();
    if (root.querySelector(':scope > .ui-settings-page__close')) root.setAttribute('data-ui-closable', '');
    // A window with a bar of its own keeps the button there and hands it over: { close: button }.
    if (o.close && !root.contains(o.close)) o.close.addEventListener('click', close);
    if (input) { input.addEventListener('input', onInput); input.addEventListener('keydown', onKey); }
    root.addEventListener('click', onClick);
    main.addEventListener('focusin', onFocus);
    if (hash) {
      global.addEventListener('popstate', onHash);
      global.addEventListener('hashchange', onHash);
    }
    var first = links().filter(function (a) { return a.getAttribute('aria-current') && a.getAttribute('aria-current') !== 'false'; })[0];
    home = first && paneFor(target(first)) ? target(first) : panes()[0] ? panes()[0].id : null;
    var asked = hash ? paneFor(decode(global.location.hash.slice(1))) : null;
    if (asked) select(asked.node.id, true);
    else select(home, false);
    root.setAttribute('data-ui-ready', '');
    if (asked && asked.node !== asked.pane) show(asked.node.id, { history: false });

    var controller = {
      show: show,
      search: function (text) { if (input) input.value = text; return search(text); },
      current: current,
      words: nameClosers,   // after a change of language
      destroy: function () {
        search('');
        if (o.close && !root.contains(o.close)) o.close.removeEventListener('click', close);
        if (input) { input.removeEventListener('input', onInput); input.removeEventListener('keydown', onKey); }
        root.removeEventListener('click', onClick);
        main.removeEventListener('focusin', onFocus);
        global.removeEventListener('popstate', onHash);
        global.removeEventListener('hashchange', onHash);
        root.removeAttribute('data-ui-ready');
        root.removeAttribute('data-open');
        if (none) none.remove();
        if (root.__uiSettingsPage === controller) root.__uiSettingsPage = null;
      }
    };
    root.__uiSettingsPage = controller;
    return controller;
  }

  // saveBar(bar, { watch, onSave, onDiscard, guard })
  //   For fields that save together. `watch` is the form or element that holds them. The bar
  //   appears when a value differs from the last saved one, counts the changes, and has a
  //   [data-ui-save] and a [data-ui-discard] button. onSave(changed) may return a promise:
  //   the bar waits for it, and a rejection keeps the changes and shows its message (a
  //   request that got no answer at all is said in plain words). Reject when it takes too
  //   long: until the promise settles the bar waits. Submitting the form saves too.
  //   Call reset() after filling the fields from script: what they hold then counts as saved.
  //   Closing the page with unsaved changes asks first, unless guard is false.
  //   The bar stays at the top of what scrolls: it is moved to the start of its parent (under the
  //   heading of a settings section). data-ui-place="bottom" on the bar leaves it where it is
  //   written, at the bottom, as before 3.0.
  // Returns { update(), save(), discard(), reset(), dirty(), destroy() }.
  function saveBar(bar, opts) {
    var o = opts || {};
    if (bar.__uiSaveBar) bar.__uiSaveBar.destroy();
    var watch = o.watch || bar.parentNode;
    var text = bar.querySelector('.ui-savebar__text');
    var saveBtn = bar.querySelector('[data-ui-save]');
    var dropBtn = bar.querySelector('[data-ui-discard]');
    var saved = [];
    var busy = false;
    var plain = false;  // the error shown is this file's own words
    if (!text) { text = el('span', 'ui-savebar__text'); bar.insertBefore(text, bar.firstChild); }
    var place = bar.getAttribute('data-ui-place') === 'bottom' ? 'bottom' : 'top';
    if (place === 'top' && bar.parentElement) {
      var first = bar.parentElement.firstElementChild;
      if (first && first !== bar && first.matches('.ui-settings-pane__head')) first = first.nextElementSibling;
      if (first !== bar) bar.parentElement.insertBefore(bar, first);
    }

    function fields() {
      return [].filter.call(watch.querySelectorAll('input, select, textarea'), function (c) {
        return !bar.contains(c) && !/^(button|submit|reset|file|hidden|search)$/.test(c.type) && !c.closest('[data-ui-save="off"]');
      });
    }
    // A list with several choices is its whole selection, not the first of them.
    function read(c) {
      if (c.type !== 'select-multiple') return readValue(c);
      return JSON.stringify([].filter.call(c.options, function (x) { return x.selected; }).map(function (x) { return x.value; }));
    }
    function write(c, value) {
      if (c.type !== 'select-multiple') { writeValue(c, value); return; }
      var on = JSON.parse(value);
      [].forEach.call(c.options, function (x) { x.selected = on.indexOf(x.value) >= 0; });
    }
    // What the page gave a control that came later than the last save.
    function pageValue(c) {
      if (c.type === 'checkbox' || c.type === 'radio') return String(c.defaultChecked);
      if (c.tagName !== 'SELECT') return c.defaultValue;
      var on = [].filter.call(c.options, function (x) { return x.defaultSelected; });
      if (c.type === 'select-multiple') return JSON.stringify(on.map(function (x) { return x.value; }));
      var one = on[on.length - 1] || [].filter.call(c.options, function (x) { return !x.disabled; })[0];
      return one ? one.value : read(c);
    }
    function known(c) {
      for (var i = 0; i < saved.length; i++) if (saved[i].control === c) return saved[i];
      return null;
    }
    function reset() {
      saved = fields().map(function (c) { return { control: c, value: read(c) }; });
      bar.removeAttribute('data-state');
      update();
    }
    function changed() {
      return fields().filter(function (c) {
        var k = known(c);
        if (!k) { k = { control: c, value: pageValue(c) }; saved.push(k); }
        // One radio group is one change: count the one that is now on.
        return c.type === 'radio' ? c.checked && k.value !== 'true' : read(c) !== k.value;
      });
    }
    // The bar must not hide the field in use: its parent is told how much room it takes, and a
    // field it would cover moves up.
    function clear() {
      var home = bar.parentElement;
      if (!home) return;
      if (bar.hidden) { home.removeAttribute('data-ui-savebar'); home.style.removeProperty('--ui-savebar-room'); return; }
      home.setAttribute('data-ui-savebar', place);
      home.style.setProperty('--ui-savebar-room', Math.ceil(bar.offsetHeight + 28) + 'px');
      var c = doc.activeElement;
      if (!c || !watch.contains(c) || bar.contains(c)) return;
      var f = c.getBoundingClientRect(), b = bar.getBoundingClientRect();
      if (f.bottom > b.top && f.top < b.bottom) c.scrollIntoView({ block: 'nearest' });
    }
    function update() {
      var n = changed().length;
      if (!n) bar.removeAttribute('data-state');
      var fresh = bar.hidden && n;
      bar.hidden = !n;
      if (n && bar.getAttribute('data-state') !== 'error') text.textContent = t('unsaved', bar, { count: formatNumber(n) });
      if (fresh) {
        // A search may have put away the box the bar is in.
        for (var p = bar.parentElement; p; p = p.parentElement) p.removeAttribute('data-ui-miss');
        announce(text.textContent, bar);
      }
      if (fresh || !n) clear();
      flag(n);
      return n;
    }
    // On a settings page the list marks the section that holds the changes, so they are not
    // forgotten in another section.
    function flag(n) {
      bar.__uiUnsaved = n;
      var pane = bar.closest('.ui-settings-pane[id]');
      var page = pane && pane.closest('.ui-settings-page');
      if (!page) return;
      n = 0;
      [].forEach.call(pane.querySelectorAll('.ui-savebar'), function (b) { n += b.__uiUnsaved || 0; });
      [].forEach.call(page.querySelectorAll('.ui-nav__item'), function (a) {
        if ((a.getAttribute('data-pane') || (a.getAttribute('href') || '').replace(/^[^#]*#/, '')) !== pane.id) return;
        var dot = a.querySelector('.ui-settings-page__unsaved');
        if (!n) { if (dot) dot.remove(); return; }
        if (!dot) {
          dot = el('span', 'ui-settings-page__unsaved');
          dot.setAttribute('role', 'img');
          a.appendChild(dot);
        }
        dot.setAttribute('aria-label', t('unsaved', bar, { count: formatNumber(n) }));
      });
    }
    // The control, or what is in sight of it when it is in a closed drop-down.
    function land(c) {
      var spot = c;
      for (var d = c.closest('details'); d; d = d.parentNode.closest('details')) {
        if (!d.open && !(d.querySelector('summary') || d).contains(c)) spot = d.querySelector('summary') || d;
      }
      if (!spot.getClientRects().length) {  // a search put it away
        var page = bar.closest('.ui-settings-page');
        spot = page && page.querySelector('.ui-search > .ui-input') || spot;
      }
      spot.focus();
    }
    function lock(on) {
      busy = on;
      if (!saveBtn) return;
      if (on) saveBtn.setAttribute('aria-busy', 'true'); else saveBtn.removeAttribute('aria-busy');
      if (dropBtn) dropBtn.disabled = on;
    }
    function save() {
      var list = changed();
      if (busy || !list.length) return Promise.resolve(false);
      var sent = list.map(function (c) { return { control: c, value: read(c) }; });
      lock(true);
      bar.removeAttribute('data-state');
      text.textContent = t('saving', bar);
      return new Promise(function (resolve) { resolve(typeof o.onSave === 'function' ? o.onSave(list) : null); }).then(function (ok) {
        lock(false);
        if (ok === false) { update(); return false; }  // the app showed the bad fields itself
        // What was sent is saved; anything typed while it was on its way still counts.
        sent.forEach(function (s) {
          if (s.control.type === 'radio') {
            saved.forEach(function (k) { if (k.control.type === 'radio' && k.control.name === s.control.name) k.value = String(k.control === s.control); });
          } else known(s.control).value = s.value;
        });
        var held = bar.contains(doc.activeElement);
        if (!update()) {
          toast(t('saved', bar), { kind: 'success' });
          if (held && sent[0].control.isConnected) land(sent[0].control);
        }
        return true;
      }, function (err) {
        lock(false);
        bar.setAttribute('data-state', 'error');
        // When nothing answered, or not in time, fetch() has words for programmers.
        plain = !(err && err.message) || /^(TypeError|TimeoutError|AbortError)$/.test(err.name);
        text.textContent = plain ? t('notSaved', bar) : err.message;
        bar.hidden = false;
        clear();
        announce(text.textContent, bar);
        return false;
      });
    }
    function discard() {
      if (busy) return;
      var list = changed(), all = saved.slice();
      all.forEach(function (k) {
        if (read(k.control) === k.value) return;
        write(k.control, k.value);
        validate(k.control, null);
      });
      // In a radio group the one that is on again is the one that changed.
      list = list.map(function (c) {
        if (c.type !== 'radio') return c;
        var on = all.filter(function (k) { return k.control.type === 'radio' && k.control.name === c.name && k.control.form === c.form && k.control.checked; })[0];
        return on ? on.control : c;
      });
      list.forEach(function (c) { fire(c, 'input'); fire(c, 'change'); });
      bar.removeAttribute('data-state');
      if (typeof o.onDiscard === 'function') o.onDiscard(list);
      update();
      if (list[0]) land(list[0]);
    }
    function onEdit(e) {
      if (bar.contains(e.target)) return;
      bar.removeAttribute('data-state');
      if (!busy) update();
    }
    function onLeave(e) {
      if (o.guard === false || !watch.isConnected || !changed().length) return;
      e.preventDefault();
      e.returnValue = '';
    }

    // Enter in a field: the page must not load again and take the changes with it.
    function onSubmit(e) {
      if (e.defaultPrevented) return;
      e.preventDefault();
      save();
    }
    // Browsers send a form on Enter only when it has one field or a submit button.
    function onEnter(e) {
      var c = e.target;
      if (e.key !== 'Enter' || e.isComposing || e.keyCode === 229 || e.defaultPrevented || bar.contains(c) || c.tagName !== 'INPUT' ||
        /^(button|submit|reset|image|file|checkbox|radio|search)$/.test(c.type) || c.closest('[data-ui-save="off"]')) return;
      if (!c.form) { e.preventDefault(); save(); return; }
      if (!watch.contains(c.form) || c.form.querySelector('button:not([type]), [type="submit"], [type="image"]')) return;
      e.preventDefault();
      c.form.requestSubmit();
    }
    // The bar's own words, again when the language changes.
    function speak() {
      fill(saveBtn, 'save');
      fill(dropBtn, 'discard');
      if (busy) text.textContent = t('saving', bar);
      else if (bar.getAttribute('data-state') !== 'error') update();
      else if (plain) text.textContent = t('notSaved', bar);
    }

    if (saveBtn) saveBtn.addEventListener('click', save);
    if (dropBtn) dropBtn.addEventListener('click', discard);
    watch.addEventListener('submit', onSubmit);
    watch.addEventListener('keydown', onEnter);
    watch.addEventListener('input', onEdit);
    watch.addEventListener('change', onEdit);
    global.addEventListener('beforeunload', onLeave);
    reset();
    speak();
    var controller = {
      update: update, save: save, discard: discard, reset: reset, speak: speak,
      dirty: function () { return changed().length > 0; },
      destroy: function () {
        if (saveBtn) saveBtn.removeEventListener('click', save);
        if (dropBtn) dropBtn.removeEventListener('click', discard);
        watch.removeEventListener('input', onEdit);
        watch.removeEventListener('change', onEdit);
        watch.removeEventListener('submit', onSubmit);
        watch.removeEventListener('keydown', onEnter);
        global.removeEventListener('beforeunload', onLeave);
        flag(0);
        if (bar.parentElement) { bar.parentElement.removeAttribute('data-ui-savebar'); bar.parentElement.style.removeProperty('--ui-savebar-room'); }
        if (bar.__uiSaveBar === controller) bar.__uiSaveBar = null;
      }
    };
    bar.__uiSaveBar = controller;
    return controller;
  }
  /*@end*/

  /* ---- Icons and emoji ---------------------------------------------------- */

  // icon name -> the emoji and symbols that stand for it (src/icons/icons.json; the
  // build fills this in).
  var ICONS = /*@icons*/{"plus":["\u2795","\uff0b","\u271a"],"x":["\u2715","\u00d7","\u2716","\u2717","\u2718","\u274e"],"check":["\u2713","\u2714","\u2611"],"pencil":["\u270f","\ud83d\udcdd","\u2712","\ud83d\udd8a","\ud83d\udd8b"],"trash":["\ud83d\uddd1"],"copy":["\u29c9"],"save":["\ud83d\udcbe","\ud83d\udcbf","\ud83d\udcc0"],"download":["\u2913"],"upload":["\ud83d\udce4","\u2912"],"refresh-cw":["\ud83d\udd04","\ud83d\udd03","\ud83d\udd01","\u21bb","\u27f3","\u21ba","\u27f2"],"shuffle":["\ud83d\udd00"],"undo-2":["\u238c","\u21b6"],"minus":["\u2796"],"redo-2":["\u21b7"],"scissors":["\u2702"],"crop":[],"combine":[],"lasso":[],"polygon":[],"columns":[],"reply":["\u21a9"],"search":["\ud83d\udd0d","\ud83d\udd0e"],"link":["\ud83d\udd17"],"unlink":[],"external-link":["\u2197","\u2b08"],"pin":["\ud83d\udccc","\ud83d\udccd"],"archive":["\ud83d\uddc3","\ud83d\udce6"],"tag":["\ud83c\udff7","\ud83d\udd16"],"flag":["\ud83d\udea9","\ud83c\udfc1","\ud83c\udff3","\ud83c\udff4"],"eraser":["\ud83e\uddf9","\ud83e\uddfd"],"eye":["\ud83d\udc41","\ud83d\udc40"],"eye-off":["\ud83d\ude48"],"sliders-horizontal":["\ud83c\udf9b","\ud83c\udf9a"],"user-plus":[],"list-checks":[],"menu":["\u2630","\u2261"],"ellipsis":["\u2026","\u22ef"],"ellipsis-vertical":["\u22ee"],"chevron-down":["\u25be","\u25bc","\u2304","\ud83d\udd3d"],"chevron-up":["\u25b4","\u25b2","\u2303","\ud83d\udd3c"],"chevron-right":["\u25b8","\u25b9","\u203a","\u276f"],"chevron-left":["\u25c2","\u25c0","\u25c3","\u2039","\u276e"],"arrow-left":["\u2190","\u2b05","\ud83d\udd19"],"arrow-right":["\u2192","\u27a1","\u27f6"],"arrow-up":["\u2191","\u2b06"],"arrow-down":["\u2193","\u2b07"],"arrow-up-down":["\u21c5","\u2195"],"grip-vertical":["\u283f","\u22ee\u22ee","\u28ff"],"list":[],"maximize-2":["\u26f6","\u2922"],"info":["\u2139","\u24d8","\ud83d\udca1"],"triangle-alert":["\u26a0","\u2757","\u2755","\u203c","\ud83d\udea8"],"circle-check":["\u2705","\ud83d\udfe2"],"circle-x":["\u274c","\ud83d\uded1","\ud83d\udd34"],"ban":["\ud83d\udeab","\u26d4"],"circle-question-mark":["\u2753","\u2754","\u2049","\ud83e\udd14"],"bell":["\ud83d\udd14","\ud83d\udce3","\ud83d\udce2"],"clock":["\u23f0","\u23f1","\u23f2","\u231a","\u231b","\u23f3","\ud83d\udd50","\ud83d\udd51","\ud83d\udd52","\ud83d\udd53","\ud83d\udd54","\ud83d\udd55","\ud83d\udd56","\ud83d\udd57","\ud83d\udd58","\ud83d\udd59","\ud83d\udd5a","\ud83d\udd5b"],"history":["\ud83d\udd70"],"activity":["\ud83e\ude7a","\ud83d\udc93"],"cloud-off":[],"settings":["\u2699","\ud83d\udd29"],"wrench":["\ud83d\udd27","\ud83d\udee0","\ud83d\udd28","\ud83e\uddf0"],"palette":["\ud83c\udfa8","\ud83d\udd8c"],"sun":["\u2600","\ud83c\udf1e","\ud83d\udd06","\ud83d\udd05"],"moon":["\ud83c\udf19","\ud83c\udf1b","\ud83c\udf1c","\u263e","\u263d"],"folder":["\ud83d\udcc1","\ud83d\udcc2","\ud83d\uddc2"],"file-text":["\ud83d\udcc4","\ud83d\udcc3","\ud83d\udcd1","\ud83d\udcdc","\ud83d\udcf0","\ud83d\udcd5"],"book-open":["\ud83d\udcd6","\ud83d\udcda","\ud83d\udcd8","\ud83d\udcd7","\ud83d\udcd9","\ud83d\udcd3","\ud83d\udcd4","\ud83d\udcd2"],"bookmark":[],"star":[],"git-branch":[],"clipboard-list":["\ud83d\udccb","\ud83d\udcbc","\ud83d\uddd2"],"paperclip":["\ud83d\udcce","\ud83d\udd87"],"image":["\ud83d\uddbc","\ud83c\udf9e"],"image-off":[],"camera":["\ud83d\udcf7","\ud83d\udcf8"],"message-circle":["\ud83d\udcac","\ud83d\udde8","\ud83d\udcad","\ud83d\uddef"],"messages-square":[],"mail":["\u2709","\ud83d\udce7","\ud83d\udce8","\ud83d\udce9","\ud83d\udcee"],"mail-open":[],"inbox":["\ud83d\udce5","\ud83d\udcec","\ud83d\udced","\ud83d\udceb","\ud83d\udcea"],"send":[],"chart-column":["\ud83d\udcca","\ud83d\udcc8","\ud83d\udcc9"],"puzzle":["\ud83e\udde9"],"code":[],"music":["\ud83c\udfb5","\ud83c\udfb6","\ud83c\udfbc"],"target":["\ud83c\udfaf"],"user":["\ud83d\udc64","\ud83e\uddd1","\ud83d\udc68","\ud83d\udc69","\ud83d\ude4b"],"users":["\ud83d\udc65","\ud83d\udc6a"],"bot":["\ud83e\udd16","\ud83d\udc7e"],"brain":["\ud83e\udde0"],"sparkles":["\u2728","\ud83c\udf1f","\ud83d\udcab","\u2b50"],"life-buoy":["\ud83d\udedf","\ud83c\udd98"],"lock":["\ud83d\udd12","\ud83d\udd10","\ud83d\udd0f"],"lock-open":["\ud83d\udd13"],"log-out":["\ud83d\udeaa"],"key":["\ud83d\udd11","\ud83d\udddd"],"shield":["\ud83d\udee1"],"shield-check":[],"shield-alert":[],"monitor":["\ud83d\udda5","\ud83d\udcbb","\ud83d\udcfa"],"smartphone":["\ud83d\udcf1","\ud83d\udcf2"],"terminal":["\u2328"],"cpu":[],"database":["\ud83d\uddc4","\ud83d\udee2"],"gauge":[],"power":["\u23fb","\u23fc","\u2b58"],"plug":["\ud83d\udd0c","\ud83d\udd0b"],"globe":["\ud83c\udf10","\ud83c\udf0d","\ud83c\udf0e","\ud83c\udf0f","\ud83d\uddfa"],"flask-conical":["\ud83e\uddea","\u2697","\ud83d\udd2c"],"zap":["\u26a1","\ud83d\udd25","\ud83d\ude80"],"play":["\u25b6","\u23ef","\u25ba"],"pause":["\u23f8"],"volume":["\ud83d\udd0a","\ud83d\udd09","\ud83d\udd08"],"volume-off":["\ud83d\udd07"],"square":["\u23f9","\u25a0","\u25fc","\u2b1b"],"mic":["\ud83c\udfa4","\ud83c\udf99"],"thumbs-up":["\ud83d\udc4d","\ud83d\udc4c"],"thumbs-down":["\ud83d\udc4e"]}/*@end-icons*/;
  var SVG = 'http://www.w3.org/2000/svg';
  var sprite = (script && script.getAttribute('data-icons')) || base + 'icons.svg';
  var byEmoji = {};
  Object.keys(ICONS).forEach(function (name) {
    ICONS[name].forEach(function (emoji) { byEmoji[emojiKey(emoji)] = name; });
  });

  /*@piece emoji*/
  // A pictograph or flag, with its variation selector, skin tone and ZWJ parts.
  var EMOJI = null;
  var SHOWN = null;  // ...and drawn as an emoji by default, not as a text symbol like ↗
  try {
    EMOJI = new RegExp('(?:\\p{Regional_Indicator}{2}|[#*0-9]\\uFE0F?\\u20E3|\\p{Extended_Pictographic}[\\uFE0E\\uFE0F]?\\p{Emoji_Modifier}?' +
      '(?:\\u200D\\p{Extended_Pictographic}[\\uFE0E\\uFE0F]?\\p{Emoji_Modifier}?)*)', 'gu');
    SHOWN = new RegExp('^\\p{Emoji_Presentation}|[\\uFE0F\\u200D\\u20E3]', 'u');
  } catch (e) { EMOJI = null; }
  /*@end*/

  function emojiKey(text) {
    return String(text).replace(/[︎️]|\uD83C[\uDFFB-\uDFFF]/g, '');
  }

  // iconFor('⚙️') -> 'settings'; null when no icon means it. A ZWJ sequence (🧑‍💻)
  // falls back to its first emoji.
  function iconFor(text) {
    var key = emojiKey(String(text == null ? '' : text).trim());
    var has = Object.prototype.hasOwnProperty;
    if (has.call(byEmoji, key)) return byEmoji[key];
    var first = key.split('‍')[0];
    return has.call(byEmoji, first) ? byEmoji[first] : null;
  }

  // <use> cannot reach a sprite on another origin (the CDN install), so that sprite
  // is fetched once and put in the page, its ids prefixed with ui-icon-.
  var crossOrigin = null;
  var inlined = null;
  function href(name) {
    if (crossOrigin === null) {
      // self.origin, not location.origin: an about:srcdoc frame shares its parent's origin.
      try { crossOrigin = new URL(sprite, doc.baseURI).origin !== (global.origin || global.location.origin); }
      catch (e) { crossOrigin = false; }
    }
    if (!crossOrigin) return sprite + '#' + name;
    if (!inlined && global.fetch) {
      inlined = global.fetch(sprite).then(function (r) { return r.ok ? r.text() : ''; }).then(function (text) {
        var parsed = new global.DOMParser().parseFromString(text, 'image/svg+xml').documentElement;
        if (!parsed || parsed.nodeName !== 'svg') return;
        var symbols = parsed.querySelectorAll('symbol[id]');
        for (var i = 0; i < symbols.length; i++) symbols[i].id = 'ui-icon-' + symbols[i].id;
        var host = doc.importNode(parsed, true);
        host.setAttribute('aria-hidden', 'true');
        hide(host, false);
        (doc.body || doc.documentElement).appendChild(host);
      }).catch(function () {});
    }
    return '#ui-icon-' + name;
  }

  // icon('trash', { label: 'Delete', size: 'sm' }) -> <svg class="ui-icon"> that uses
  // the sprite. With no label it is decoration (aria-hidden); with one, an image.
  function icon(name, opts) {
    opts = opts || {};
    if (!Object.prototype.hasOwnProperty.call(ICONS, name) && global.console) {
      global.console.warn('UIComponents.icon: no icon named "' + name + '" (see ui-theme/icons.json)');
    }
    var svg = doc.createElementNS(SVG, 'svg');
    // A size of its own, for a page where the stylesheet is late or missing (an <svg> with
    // none is 300 by 150 px); .ui-icon and its sizes in the stylesheet override it.
    svg.setAttribute('width', '20');
    svg.setAttribute('height', '20');
    svg.setAttribute('class', 'ui-icon' + (opts.size ? ' ui-icon--' + opts.size : '') +
      (opts.className ? ' ' + opts.className : ''));
    if (opts.label) {
      svg.setAttribute('role', 'img');
      svg.setAttribute('aria-label', opts.label);
    } else {
      svg.setAttribute('aria-hidden', 'true');
    }
    var use = doc.createElementNS(SVG, 'use');
    use.setAttribute('href', href(name));
    svg.appendChild(use);
    return svg;
  }

  function icons() { return Object.keys(ICONS); }

  /*@piece emoji*/
  // One emoji drawn in a style: 'icon' swaps it for its icon (the emoji stays in the
  // page for copy, find and screen readers) or, with no icon, falls back to 'text';
  // 'text' is the text colour; 'color' keeps its colours.
  function emojiNode(seq, style) {
    var name = style === 'icon' ? iconFor(seq) : null;
    if (name) {
      var frag = doc.createDocumentFragment();
      frag.appendChild(icon(name));
      frag.appendChild(el('span', 'ui-visually-hidden', seq));
      return frag;
    }
    if (style === 'color') return el('span', 'ui-emoji--color', seq);
    var bare = seq.replace(/[︎️]/g, '');
    // U+FE0E asks for the text glyph; it is only valid after a single code point.
    return el('span', 'ui-emoji', Array.from(bare).length === 1 ? bare + '︎' : seq);
  }

  var NO_EMOJIFY = 'code, pre, kbd, samp, script, style, textarea, input, select, svg, [contenteditable], ' +
    '.ui-emoji, .ui-emoji--color, .ui-visually-hidden';

  // emojify(element, style): draws the emoji in the element's text in one style
  // ('icon' by default, 'text' or 'color'). A text node that is nothing but one mapped
  // symbol (a button reading ⚙ or ✕) also becomes its icon. Code, inputs and editable
  // text are left alone. Returns how many it changed; running it again changes none.
  function emojify(root, style) {
    style = style === 'text' || style === 'color' ? style : 'icon';
    if (!EMOJI || !root) return 0;
    var walker = doc.createTreeWalker(root, 4 /* NodeFilter.SHOW_TEXT */);
    var nodes = [];
    var node;
    while ((node = walker.nextNode())) {
      var parent = node.parentElement;
      var area = parent && parent.closest('[data-ui-emoji]');
      // A nested [data-ui-emoji] area keeps its own style (init() does it).
      if (parent && !parent.closest(NO_EMOJIFY) && !(area && area !== root && root.contains(area))) nodes.push(node);
    }
    var count = 0;
    for (var i = 0; i < nodes.length; i++) {
      var text = nodes[i].nodeValue;
      var lone = style === 'icon' && text.trim() && iconFor(text) ? text.trim() : null;
      var out = doc.createDocumentFragment();
      var last = 0;
      var changed = 0;
      var m;
      EMOJI.lastIndex = 0;
      while ((m = EMOJI.exec(text))) {
        if (!lone && !SHOWN.test(m[0])) continue;
        if (lone && m[0] !== lone) continue;
        if (m.index > last) out.appendChild(doc.createTextNode(text.slice(last, m.index)));
        out.appendChild(emojiNode(m[0], style));
        last = m.index + m[0].length;
        changed++;
      }
      if (lone && !changed) {  // a mapped text symbol (✕ ▸ ☰) that is not a pictograph
        last = text.indexOf(lone);
        if (last) out.appendChild(doc.createTextNode(text.slice(0, last)));
        out.appendChild(emojiNode(lone, style));
        last += lone.length;
        changed = 1;
      }
      if (!changed) continue;
      if (last < text.length) out.appendChild(doc.createTextNode(text.slice(last)));
      nodes[i].parentNode.replaceChild(out, nodes[i]);
      count += changed;
    }
    return count;
  }
  /*@end*/

  /*@piece menus*/
  /* ---- Menus and popovers ------------------------------------------------ */

  var MENU_ITEM = '.ui-menu__item, [role="menuitem"], [role="menuitemcheckbox"], [role="menuitemradio"]';
  var anchorCSS = !!(global.CSS && global.CSS.supports && global.CSS.supports('anchor-name: --a'));
  var lastInvoker = null;

  function menuItems(menu) {
    return [].slice.call(menu.querySelectorAll(MENU_ITEM)).filter(function (n) {
      return n.closest('.ui-menu, [popover]') === menu && usable(n);
    });
  }

  // Where the browser has no CSS anchor positioning: below the button, aligned with its
  // start edge, flipped above or to the other side when there is no room.
  function placeBy(pop, anchor) {
    if (!anchor || !anchor.getBoundingClientRect) return;
    var a = anchor.getBoundingClientRect();
    var st = pop.style;
    pop.setAttribute('data-ui-placed', '');
    st.position = 'fixed';
    st.margin = '0';
    st.inset = 'auto';
    st.left = '0px';
    st.top = '0px';
    var w = pop.offsetWidth;
    var h = pop.offsetHeight;
    var vw = doc.documentElement.clientWidth;
    var vh = doc.documentElement.clientHeight;
    var rtl = global.getComputedStyle(anchor).direction === 'rtl';
    var x = rtl ? a.right - w : a.left;
    if (x + w > vw - 8) x = Math.max(8, rtl ? vw - w - 8 : a.right - w);
    if (x < 8) x = rtl ? Math.min(a.left, vw - w - 8) : 8;
    var y = a.bottom + 6;
    if (y + h > vh - 8 && a.top - 6 - h >= 8) y = a.top - 6 - h;
    st.left = Math.max(8, x) + 'px';
    st.top = Math.max(8, y) + 'px';
  }

  doc.addEventListener('click', function (e) {
    var inv = e.target && e.target.closest ? e.target.closest('[popovertarget], [commandfor]') : null;
    if (inv) lastInvoker = inv;
  }, true);

  var POP = '.ui-menu[popover], .ui-popover[popover]';
  var PLACE_PROPS = ['top', 'left', 'right', 'bottom', 'inset', 'inset-block', 'inset-inline',
    'inset-block-start', 'inset-block-end', 'inset-inline-start', 'inset-inline-end', 'position-area'];

  // True when the app positions the popover itself: inline coordinates, or a rule of its
  // own that moves it off the browser's default (inset 0, centred), or a position-area.
  function appPlaced(pop) {
    for (var i = 0; i < PLACE_PROPS.length; i++) {
      if (pop.style.getPropertyValue(PLACE_PROPS[i])) return true;
    }
    var cs = global.getComputedStyle(pop);
    if (cs.positionArea && cs.positionArea !== 'none') return true;
    return [cs.top, cs.right, cs.bottom, cs.left].some(function (v) { return v !== '0px'; });
  }

  // Before it shows (so nothing jumps): anchor the popover to the button that opened it,
  // unless the app placed it or nothing opened it (showPopover() with no source).
  doc.addEventListener('beforetoggle', function (e) {
    var pop = e.target;
    if (e.newState !== 'open' || !pop || !pop.matches || !pop.matches(POP)) return;
    var inv = e.source || (lastInvoker && (lastInvoker.getAttribute('popovertarget') === pop.id ||
      lastInvoker.getAttribute('commandfor') === pop.id) ? lastInvoker : null);
    lastInvoker = null;
    pop.__uiInvoker = inv;
    if (pop.hasAttribute('data-ui-placed')) {  // our own coordinates from the last opening
      ['position', 'margin', 'inset', 'left', 'top'].forEach(function (k) { pop.style.removeProperty(k); });
      pop.removeAttribute('data-ui-placed');
    }
    pop.removeAttribute('data-ui-anchored');
    pop.__uiPlace = false;
    if (!inv || appPlaced(pop)) return;
    if (anchorCSS) pop.setAttribute('data-ui-anchored', ''); else pop.__uiPlace = true;
  }, true);

  doc.addEventListener('toggle', function (e) {
    var pop = e.target;
    if (!pop || !pop.matches || !pop.matches(POP)) return;
    if (e.newState === 'open') {
      if (pop.__uiPlace) placeBy(pop, pop.__uiInvoker);
      if (pop.matches('.ui-menu')) {
        var items = menuItems(pop);
        var checked = items.filter(function (n) { return n.getAttribute('aria-checked') === 'true'; })[0];
        if (items.length) (checked || items[0]).focus();
      }
    } else {
      var back = pop.__uiInvoker;
      var a = doc.activeElement;
      if (back && back.isConnected && (!a || a === doc.body || pop.contains(a))) {
        try { back.focus(); } catch (err) { /* gone */ }
      }
    }
  }, true);

  doc.addEventListener('keydown', function (e) {
    var menu = e.target && e.target.closest ? e.target.closest('.ui-menu') : null;
    if (!menu || e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey) return;
    var items = menuItems(menu);
    if (!items.length) return;
    var i = items.indexOf(doc.activeElement);
    var next = null;
    if (e.key === 'ArrowDown') next = items[(i + 1) % items.length];
    else if (e.key === 'ArrowUp') next = items[(i - 1 + items.length) % items.length];
    else if (e.key === 'Home' || e.key === 'PageUp') next = items[0];
    else if (e.key === 'End' || e.key === 'PageDown') next = items[items.length - 1];
    else if (e.key === 'Tab' && menu.hasAttribute('popover')) { hidePop(menu); return; }
    else if (e.key.length === 1 && e.key !== ' ') {
      var key = e.key.toLowerCase();
      for (var k = 1; k <= items.length; k++) {
        var cand = items[(i + k + items.length) % items.length];
        if (cand.textContent.trim().toLowerCase().indexOf(key) === 0) { next = cand; break; }
      }
    }
    if (next) { e.preventDefault(); next.focus(); }
  });

  doc.addEventListener('click', function (e) {
    var item = e.target && e.target.closest ? e.target.closest(MENU_ITEM) : null;
    var menu = item && item.closest('.ui-menu[popover]');
    if (!menu || !usable(item) || item.hasAttribute('data-ui-keep-open')) return;
    global.setTimeout(function () { hidePop(menu); }, 0);
  });
  /*@end*/

  /* ---- Tooltips, roving focus, search, dialogs ----------------------------- */

  // Esc hides the tooltip under the pointer or on the focused element (WCAG 1.4.13)
  // until the pointer leaves it or focus moves on.
  doc.addEventListener('keydown', function (e) {
    if (e.key !== 'Escape') return;
    var hovered = doc.querySelectorAll('[data-ui-tooltip]:hover');
    var list = [].slice.call(hovered);
    var a = doc.activeElement;
    if (a && a.closest) { var f = a.closest('[data-ui-tooltip]'); if (f) list.push(f); }
    list.forEach(function (n) {
      if (n.hasAttribute('data-ui-tooltip-hidden')) return;
      n.setAttribute('data-ui-tooltip-hidden', '');
      var clear = function () {
        n.removeAttribute('data-ui-tooltip-hidden');
        n.removeEventListener('pointerleave', clear);
        n.removeEventListener('focusout', clear);
      };
      n.addEventListener('pointerleave', clear);
      n.addEventListener('focusout', clear);
    });
  }, true);

  // data-ui-roving on a toolbar, tablist or group: one tab stop, arrow keys between the
  // controls (reversed on a right-to-left page), Home and End.
  var ROVE_ITEM = 'button, a[href], [role="tab"], [role="radio"], input, [tabindex]';

  // The box's own controls: not those of another roving box inside it, and not the items of
  // a menu or popover that opens from it.
  function roveItems(box) {
    return [].slice.call(box.querySelectorAll(ROVE_ITEM)).filter(function (n) {
      var pop = n.closest('[popover]');
      return n.closest('[data-ui-roving]') === box && !(pop && pop !== box && box.contains(pop)) && usable(n);
    });
  }

  function rove(box, current) {
    var items = roveItems(box);
    if (!items.length) return;
    if (items.indexOf(current) < 0) {
      current = items.filter(function (n) {
        return n.getAttribute('aria-selected') === 'true' || n.getAttribute('aria-pressed') === 'true' ||
          (n.hasAttribute('aria-current') && n.getAttribute('aria-current') !== 'false');
      })[0] || items[0];
    }
    items.forEach(function (n) { n.tabIndex = n === current ? 0 : -1; });
  }

  doc.addEventListener('keydown', function (e) {
    var box = e.target && e.target.closest ? e.target.closest('[data-ui-roving]') : null;
    if (!box || e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey || (e.target.matches && e.target.matches('input:not([type=checkbox]):not([type=radio]), textarea, select'))) return;
    var items = roveItems(box);
    var i = items.indexOf(e.target);
    if (i < 0) return;
    var rtl = global.getComputedStyle(box).direction === 'rtl';
    var step = { ArrowRight: rtl ? -1 : 1, ArrowLeft: rtl ? 1 : -1, ArrowDown: 1, ArrowUp: -1 }[e.key];
    var next = null;
    if (step) next = items[(i + step + items.length) % items.length];
    else if (e.key === 'Home') next = items[0];
    else if (e.key === 'End') next = items[items.length - 1];
    if (!next) return;
    e.preventDefault();
    rove(box, next);
    next.focus();
  });

  doc.addEventListener('focusin', function (e) {
    var box = e.target && e.target.closest ? e.target.closest('[data-ui-roving]') : null;
    if (box) rove(box, e.target);
  });

  doc.addEventListener('click', function (e) {
    var t0 = e.target && e.target.closest ? e.target : null;
    if (!t0) return;
    var clear = t0.closest('.ui-search__clear');
    if (clear) {
      var field = clear.parentNode && clear.parentNode.querySelector('input');
      if (field) { field.value = ''; fire(field, 'input'); fire(field, 'change'); field.focus(); }
      return;
    }
    var shut = t0.closest('.ui-dialog__close, .ui-dialog__handle');
    // The app may veto (preventDefault in its own click handler), and a submit button of a
    // method="dialog" form closes the dialog itself, with its value as the returnValue.
    var native = shut && shut.type === 'submit' && shut.form && shut.form.method === 'dialog';
    if (shut && !shut.__uiDragged && !e.defaultPrevented && !native) {
      var d = shut.closest('dialog');
      if (d && d.open) {
        if (typeof d.requestClose === 'function') d.requestClose(); else d.close();
      }
    }
    if (shut) shut.__uiDragged = false;
  });

  // Drag a sheet's handle down to close it. Pointer only; the handle is also a button.
  doc.addEventListener('pointerdown', function (e) {
    var handle = e.target && e.target.closest ? e.target.closest('.ui-dialog__handle') : null;
    var d = handle && handle.closest('dialog');
    if (!d || !d.open || e.button > 0) return;
    var y0 = e.clientY;
    var t0 = Date.now();
    var dy = 0;
    try { handle.setPointerCapture(e.pointerId); } catch (err) { /* old browser */ }
    d.setAttribute('data-dragging', '');
    function move(ev) {
      dy = Math.max(0, ev.clientY - y0);
      d.style.translate = '0 ' + dy + 'px';
    }
    function up() {
      handle.removeEventListener('pointermove', move);
      handle.removeEventListener('pointerup', up);
      handle.removeEventListener('pointercancel', up);
      d.removeAttribute('data-dragging');
      d.style.translate = '';
      var fast = dy / Math.max(1, Date.now() - t0) > 0.5;
      handle.__uiDragged = dy > 8;
      if (dy > Math.min(120, d.offsetHeight / 3) || (fast && dy > 24)) {
        if (typeof d.requestClose === 'function') d.requestClose(); else d.close();
      }
    }
    handle.addEventListener('pointermove', move);
    handle.addEventListener('pointerup', up);
    handle.addEventListener('pointercancel', up);
  });

  /*@piece fields*/
  /* ---- Auto-growing text fields ------------------------------------------- */

  var fieldSizing = !!(global.CSS && global.CSS.supports && global.CSS.supports('field-sizing', 'content'));

  // autosize(textarea): grow the field with its text up to its CSS max-height, where
  // the browser cannot (field-sizing: content). Returns { update(), destroy() }; a no-op
  // where CSS does it. init() runs it on .ui-textarea--auto and .ui-composer__input.
  function autosize(area) {
    if (!area || area.tagName !== 'TEXTAREA') return { update: function () {}, destroy: function () {} };
    if (area.__uiAutosize) return area.__uiAutosize;
    function update() {
      if (fieldSizing) return;
      area.style.height = 'auto';
      area.style.height = area.scrollHeight + (area.offsetHeight - area.clientHeight) + 'px';
    }
    area.addEventListener('input', update);
    update();
    var c = {
      update: update,
      destroy: function () { area.removeEventListener('input', update); area.style.height = ''; area.__uiAutosize = null; }
    };
    area.__uiAutosize = c;
    return c;
  }
  /*@end*/

  /* ---- Areas that scroll --------------------------------------------------- */

  // A table or a code block wider than its column scrolls sideways, and in some browsers only
  // a pointer can do it. While it overflows it is a named Tab stop, so the arrow keys scroll
  // it; when it fits again it is none. Markup that sets its own tabindex is left alone.
  var SCROLLERS = '.ui-table-wrap, .ui-codeblock pre';
  var sizes = null;
  var changes = null;
  var changed = [];

  function scrollStop(node) {
    var over = node.scrollWidth > node.clientWidth + 1 || node.scrollHeight > node.clientHeight + 1;
    if (over && !node.__uiScroll && !node.hasAttribute('tabindex')) {
      node.__uiScroll = [];
      var put = function (name, value) {
        if (node.hasAttribute(name)) return;
        node.setAttribute(name, value);
        node.__uiScroll.push(name);
      };
      put('tabindex', '0');
      if (!node.hasAttribute('aria-labelledby')) {
        var head = node.matches('pre') ? node.closest('.ui-codeblock').querySelector('.ui-codeblock__bar > :not(button)') : node.querySelector('caption');
        put('role', 'group');
        put('aria-label', (head && head.textContent.trim()) || t(node.matches('pre') ? 'code' : 'table', node));
      }
    } else if (!over && node.__uiScroll && node !== doc.activeElement) {
      node.__uiScroll.forEach(function (name) { node.removeAttribute(name); });
      node.__uiScroll = null;
    }
  }

  function watchScroll(node) {
    if (!global.ResizeObserver) return scrollStop(node);
    if (!sizes) {
      sizes = new global.ResizeObserver(function (entries) {
        entries.forEach(function (e) {
          var box = e.target.closest(SCROLLERS);
          if (box) scrollStop(box);
        });
      });
    }
    sizes.observe(node);  // calls back once at the start as well
    if (node.firstElementChild) sizes.observe(node.firstElementChild);
    // Code streamed or replaced later: the <code> inside is inline, so no size is reported.
    if (!node.matches('pre') || !global.MutationObserver) return;
    if (!changes) {
      changes = new global.MutationObserver(function (records) {
        if (!changed.length) global.requestAnimationFrame(function () { changed.splice(0).forEach(scrollStop); });
        records.forEach(function (r) {
          var at = r.target.nodeType === 1 ? r.target : r.target.parentElement;
          var box = at && at.closest(SCROLLERS);
          if (box && changed.indexOf(box) < 0) changed.push(box);
        });
      });
    }
    changes.observe(node, { childList: true, characterData: true, subtree: true });
  }

  /* ---- One bundle, one version ---------------------------------------------- */

  // A browser cache or a half-finished copy can pair this script with stylesheets of another
  // release, and the page then looks broken for no visible reason. Say so once, in the console.
  var VERSION = /*@version*/'3.0.0';
  function checkBundle() {
    if (!VERSION || !global.console || !global.getComputedStyle) return;
    var css = global.getComputedStyle(doc.documentElement);
    var bad = [];
    // A page may leave a stylesheet out on purpose: missing counts only for one it links.
    var linked = function (file) { return !!doc.querySelector('link[href*="/' + file + '"], link[href^="' + file + '"], link[href*="/ui-layered"]'); };
    var note = function (file, found, needed) {
      found = String(found || '').replace(/["'\s]/g, '');
      if (found ? found !== VERSION : needed) bad.push(file + (found ? ' is ' + found : ' is missing or older'));
    };
    if (global.UITheme) note('ui-theme.js', global.UITheme.version, true);
    note('ui-theme.css', css.getPropertyValue('--ui-file-theme'), linked('ui-theme.css'));
    note('ui-components.css', css.getPropertyValue('--ui-file-components'), linked('ui-components.css'));
    note('ui-theme-base.css', css.getPropertyValue('--ui-file-base'), false);
    if (bad.length) {
      global.console.warn('CoreForge: ui-components.js is ' + VERSION + ' but ' + bad.join(', ') +
        '. Reload without the cache; if it stays, the ui-theme/ copy is incomplete (forgeui vendor --check, or update.py --verify).');
    }
    return bad;
  }

  // An optional part (parts/ui-<name>.js) says here which release it and its stylesheet are.
  var partFiles = {};
  function part(name, version, styled) {
    partFiles[name] = version;
    if (!version || !VERSION) return;
    var check = function () {
      var css = styled ? String(global.getComputedStyle(doc.documentElement).getPropertyValue('--ui-file-' + name)).replace(/["'\s]/g, '') : version;
      if (version === VERSION && css === version) return;
      global.console.warn('CoreForge: ui-components.js is ' + VERSION + ' but part ' + name + ' is ' + version +
        (css === version ? '' : ' with ' + (css ? 'the stylesheet of ' + css : 'no ui-' + name + '.css')) + '. Copy the parts and the core together.');
    };
    if (doc.readyState === 'complete') check(); else global.addEventListener('load', check);
  }

  /* ---- For the parts and for apps ----------------------------------------- */

  // node(tag, props, ...children): builds an element without HTML strings, so text that came
  // from outside can never become markup. props: class, text, style (an object), on (an object
  // of listeners), and any attribute; true writes an empty attribute, false and null leave it out.
  var URLS = /^(?:href|src|action|formaction|xlink:href)$/i;
  function build(tag, props) {
    var n = doc.createElement(tag);
    Object.keys(props || {}).forEach(function (k) {
      var v = props[k];
      if (v === null || v === undefined || v === false) return;
      if (k === 'class') n.className = v;
      else if (k === 'text') n.textContent = String(v);
      else if (k === 'style') Object.keys(v).forEach(function (s) { if (s.indexOf('--') === 0) n.style.setProperty(s, v[s]); else n.style[s] = v[s]; });
      else if (k === 'on') Object.keys(v).forEach(function (e) { n.addEventListener(e, v[e]); });
      else if (/^on/i.test(k) || k.toLowerCase() === 'srcdoc') throw new Error('UIComponents.node: use on: { ... } for ' + k);
      else if (URLS.test(k) && !safeUrl(v)) return;
      else n.setAttribute(k, v === true ? '' : String(v));
    });
    (function add(list) {
      list.forEach(function (c) {
        if (Array.isArray(c)) add(c);
        else if (c !== null && c !== undefined && c !== false) n.appendChild(c.nodeType ? c : doc.createTextNode(String(c)));
      });
    })([].slice.call(arguments, 2));
    return n;
  }

  // still(): less motion is wanted, on this page (UITheme.comfort) or in the system. For what a script moves.
  function still() {
    var asked = doc.documentElement.getAttribute('data-motion');
    return asked === 'reduce' || (asked !== 'full' && !!global.matchMedia && global.matchMedia('(prefers-reduced-motion: reduce)').matches);
  }

  // An address a link or a picture may use: anything but one that runs script. The browser skips
  // control characters and blanks in the scheme, so they are taken out before looking.
  function safeUrl(url) {
    return !/^(?:javascript|vbscript|data:text\/html|data:application\/xhtml|data:image\/svg)/i.test(String(url).replace(/[\u0000-\u0020\u007f-\u009f]/g, ''));
  }

  // keep(key): a value kept in this browser as JSON. Every key of CoreForge starts with "ui-",
  // so a "forget me on this device" button finds them all. Blocked storage behaves as empty.
  function keep(key) {
    return {
      get: function () { try { return JSON.parse(global.localStorage.getItem(key)); } catch (e) { return null; } },
      set: function (value) { try { global.localStorage.setItem(key, JSON.stringify(value)); return true; } catch (e) { return false; } },
      clear: function () { try { global.localStorage.removeItem(key); } catch (e) { /* blocked */ } }
    };
  }

  // wire(selector, fn): fn(element) for every match, now and each time init(root) runs. What a
  // part does with markup (data-ui-split and the like) goes through here; fn must be safe to
  // call twice on one element.
  var wired = [];
  var ready = false;
  function wireIn(root, w) {
    if (!root.querySelectorAll) return;
    if (root.matches && root.matches(w.selector)) w.fn(root);
    [].forEach.call(root.querySelectorAll(w.selector), w.fn);
  }
  function wire(selector, fn) {
    var w = { selector: selector, fn: function (n) { try { fn(n); } catch (e) { global.console.error('UIComponents: ' + selector, e); } } };
    wired.push(w);
    if (ready) wireIn(doc, w);
  }

  /* ---- Page wiring ------------------------------------------------------ */

  // init([root]): fills empty copy buttons with the word for "Copy", wires every
  // .ui-setting row (words that came from the table are re-translated when it
  // changes) and runs emojify() on every [data-ui-emoji="icon|text|color"] element.
  // Runs on DOMContentLoaded and after a locale loads; call it after adding such
  // markup later.
  function init(root) {
    root = root || doc;
    if (root === doc) ensureLive();
  /*@piece emoji*/
    var areas = root.querySelectorAll ? [].slice.call(root.querySelectorAll('[data-ui-emoji]')) : [];
    if (root.matches && root.matches('[data-ui-emoji]')) areas.unshift(root);
    for (var a = 0; a < areas.length; a++) emojify(areas[a], areas[a].getAttribute('data-ui-emoji'));
  /*@end*/
  /*@piece copy*/
    var buttons = root.querySelectorAll ? root.querySelectorAll(COPY_BUTTON) : [];
    for (var i = 0; i < buttons.length; i++) {
      if (!buttons[i].hasAttribute('aria-label') || buttons[i].__uiWord) fill(buttons[i], 'copy');
    }
  /*@end*/
  /*@piece settings*/
    var rows = root.querySelectorAll ? root.querySelectorAll('.ui-setting') : [];
    for (var j = 0; j < rows.length; j++) {
      if (rows[j].__uiSetting) words(rows[j]); else setting(rows[j]);
    }
  /*@end*/
    if (!root.querySelectorAll) return;
  /*@piece states*/
    faultWords();
  /*@end*/
  /*@piece times*/
    if ((root.matches && root.matches('time[data-ui-ago]')) || root.querySelector('time[data-ui-ago]')) tickAgo();
  /*@end*/
  /*@piece settings*/
    var pages = [].slice.call(root.querySelectorAll('.ui-settings-page'));
    if (root.matches && root.matches('.ui-settings-page')) pages.unshift(root);
    pages.forEach(function (page) {
      if (page.__uiSettingsPage) [].forEach.call(page.querySelectorAll('.ui-settings-pane__back'), function (b) { name(b, 'back'); });
      if (page.__uiSettingsPage && page.__uiSettingsPage.words) page.__uiSettingsPage.words();
      else settingsPage(page);
    });
    [].forEach.call(root.querySelectorAll('.ui-savebar'), function (bar) { if (bar.__uiSaveBar) bar.__uiSaveBar.speak(); });
  /*@end*/
    var closers = root.querySelectorAll('.ui-dialog__close, .ui-dialog__handle');
    for (var c = 0; c < closers.length; c++) {
      name(closers[c], 'close');
      var inDialogForm = closers[c].form && closers[c].form.method === 'dialog';
      if (!closers[c].hasAttribute('type') && !inDialogForm) closers[c].type = 'button';
    }
    var clears = root.querySelectorAll('.ui-search__clear');
    for (var q = 0; q < clears.length; q++) name(clears[q], 'clear');
  /*@piece toasts*/
    if (region) {
      name(region, 'notifications');
      [].forEach.call(region.querySelectorAll('.ui-toast__close'), function (b) { name(b, 'dismiss'); });
    }
  /*@end*/
    var boxes = root.querySelectorAll('[data-ui-roving]');
    for (var b = 0; b < boxes.length; b++) rove(boxes[b], null);
  /*@piece fields*/
    var areas2 = root.querySelectorAll('textarea.ui-textarea--auto, textarea.ui-composer__input');
    for (var z = 0; z < areas2.length; z++) autosize(areas2[z]);
  /*@end*/
    var scrollers = [].slice.call(root.querySelectorAll(SCROLLERS));
    if (root.matches && root.matches(SCROLLERS)) scrollers.unshift(root);
    scrollers.forEach(watchScroll);
    if (root === doc) ready = true;
    wired.forEach(function (w) { wireIn(root, w); });
  }

  /*@piece copy*/
  // One delegated handler, so copy buttons added later work too.
  doc.addEventListener('click', function (e) {
    var button = e.target && e.target.closest ? e.target.closest(COPY_BUTTON) : null;
    if (!button || button.disabled || button.getAttribute('data-ui-copy') === 'off') return;
    copy(button);
  });
  /*@end*/

  resetStrings();
  doc.documentElement.setAttribute('data-ui-js', '');  // the stylesheet shows the parts this file works
  var wanted = script && script.getAttribute('data-locale');
  // Without the address of this file (bundled, inlined, a module) locales/ would be looked for
  // beside the page, where the app's own language files may be: only when the app asks.
  follow = wanted === 'auto' || (!wanted && !!base);
  var start = function () {
    init(doc);
    // After the app's own scripts had their turn: a loadLocale() of theirs wins.
    global.setTimeout(followPage, 0);
  };
  if (doc.readyState === 'loading') doc.addEventListener('DOMContentLoaded', start);
  else start();
  if (follow && global.MutationObserver) {
    new global.MutationObserver(followPage).observe(doc.documentElement, { attributes: true, attributeFilter: ['lang'] });
  }
  if (!follow && wanted && wanted !== 'off') load(wanted, null, true);
  if (doc.readyState === 'complete') checkBundle();
  else global.addEventListener('load', checkBundle);

  global.UIComponents = {
    version: VERSION,
    checkBundle: checkBundle,
    /*@piece dialogs*/
    confirm: function (arg) { return modal('confirm', arg); },
    alert: function (arg) { return modal('alert', arg); },
    prompt: function (arg) { return modal('prompt', arg); },
    /*@end*/
    /*@piece toasts*/
    toast: toast,
    dismissToast: dismissToast,
    toastLog: toastLog,
    /*@end*/
    /*@piece fields*/
    autosize: autosize,
    /*@end*/
    icon: icon,
    iconFor: iconFor,
    icons: icons,
    /*@piece emoji*/
    emojify: emojify,
    /*@end*/
    /*@piece copy*/
    copy: copy,
    /*@end*/
    /*@piece fields*/
    validate: validate,
    /*@end*/
    /*@piece settings*/
    setting: setting,
    settingState: settingState,
    settingsPage: settingsPage,
    saveBar: saveBar,
    /*@end*/
    announce: announce,
    part: part,
    parts: partFiles,
    layers: { push: pushLayer, closeAll: closeLayers, isOpen: layerOpen },
    init: init,
    wire: wire,
    node: build,
    safeUrl: safeUrl,
    still: still,
    keep: keep,
    t: t,
    strings: strings,
    setStrings: setStrings,
    resetStrings: resetStrings,
    loadLocale: loadLocale,
    locale: locale,
    formatNumber: formatNumber,
    formatDate: formatDate,
    /*@piece times*/
    timeAgo: timeAgo,
    duration: duration,
    /*@end*/
    /*@piece states*/
    empty: empty,
    fault: fault,
    /*@end*/
    fileSize: fileSize
  };
})(window);
