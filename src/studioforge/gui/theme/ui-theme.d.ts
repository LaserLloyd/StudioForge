// TypeScript declarations for the CoreForge globals.
// Add this file to tsconfig.json's "include" (or reference it with
// /// <reference path="..."/>) to type window.UITheme and window.UIComponents.

export {};

declare global {
  type UIThemeGround = 'oled' | 'dark' | 'light';

  interface UIThemeInfo {
    slug: string;
    name: string;
    family: string;
    ground: UIThemeGround;
    colorScheme: 'dark' | 'light';
    themeColor: string;
    set: 'core' | 'opt-in';
    swatch: string;
    fonts: string[];
    contrastProfile: 'standard' | 'high' | 'night';
  }

  interface UIThemeChange {
    slug: string;
    theme: UIThemeInfo;
    previous: string | null;
    /** true for the temporary switch to a light theme while printing */
    print: boolean;
    /** true while preview() shows a theme that is not the chosen one */
    preview: boolean;
  }

  /** A theme made on the device: its stylesheet, its themes, and what it was made from. */
  interface UIOwnTheme {
    css: string;
    themes: { slug: string; name: string; ground: UIThemeGround; themeColor: string; swatch: string; family: string }[];
    from?: UIColourFrom;
    version?: string;
  }
  interface UIColourFrom { colour: string; second?: string | null; black?: boolean; corners?: 'sharp' | 'normal' | 'soft' }

  type UISharedEnd = HTMLElement | null | (() => HTMLElement | null);
  type UIShared = HTMLElement | [UISharedEnd, UISharedEnd];

  /** What a person needs from every app; 'auto' is as the app and the system have it. */
  interface UIComfort {
    text: 'auto' | 'small' | 'large' | 'larger' | 'largest';
    density: 'auto' | 'compact' | 'comfortable' | 'spacious';
    lines: 'auto' | 'tight' | 'wide' | 'wider';
    font: 'auto' | 'easy' | 'system' | 'serif' | 'dyslexic';
    motion: 'auto' | 'reduce' | 'full';
    contrast: 'auto' | 'more' | 'standard';
    transparency: 'auto' | 'reduce';
  }

  interface UIThemeApi {
    readonly version: string;
    readonly config: {
      themes: string[];
      default: string;
      auto: boolean;
      storageKey: string;
      families: boolean;
      printTheme: string;
      comfortKey: string;
    };
    current(): string;
    theme(slug?: string): UIThemeInfo | null;
    list(): UIThemeInfo[];
    /** Apply and remember a theme; 'auto' follows the system's light or dark, with the two named or the app's own. */
    set(slug: string, two?: { dark?: string | null; light?: string | null }): string;
    reset(): string;
    /** What was chosen: a slug, or 'auto' while the page follows the system. */
    chosen(): string;
    /** The themes 'auto' goes between. */
    system(): { dark: string; light: string };
    /** The theme the person made (part colour): read it, keep one, or with null forget it. */
    own(record?: UIOwnTheme | null): UIOwnTheme | null;
    /** Show a theme without choosing it; without a slug, back to the chosen one. */
    preview(slug?: string): string;
    /** Read the reading comfort, change what is named, or with null forget all of it. The document hears 'ui-comfort-change'. */
    comfort(changes?: Partial<UIComfort> | null): UIComfort;
    partner(slug?: string): string | null;
    toggleFamily(): string | null;
    onChange(listener: (change: UIThemeChange) => void): () => void;
    /** After every choice, also one that repaints nothing ('auto' to the theme already showing). */
    onChoice(listener: (chosen: string) => void): () => void;
    token(name: string, element?: Element): string;
    tokens<K extends string>(names: K[], element?: Element): Record<K, string>;
    color(name: string): string;
    colors<K extends string>(names: K[]): Record<K, string>;
    mountPicker(
      target: HTMLSelectElement | HTMLElement | string,
      options?: { label?: string; coreLabel?: string; optInLabel?: string; systemLabel?: string }
    ): HTMLSelectElement | null;
    /** The words of every mounted picker that was not given its own (ui-components.js calls this with its string table). */
    setLabels(words: { label?: string; systemLabel?: string; coreLabel?: string; optInLabel?: string }): void;
  }

  interface UIDialogOptions {
    title?: string;
    message?: string;
    label?: string;
    confirmLabel?: string;
    cancelLabel?: string;
    danger?: boolean;
    /** A press outside the box answers as Cancel (default false). */
    dismissable?: boolean;
  }

  interface UIPromptOptions extends UIDialogOptions {
    value?: string;
    placeholder?: string;
    type?: string;
  }

  /** Words ui-components.js puts on the page; see locales/en.json. */
  type UIStringKey = 'cancel' | 'ok' | 'confirm' | 'input' | 'message' | 'value' | 'copy' | 'copied' |
    'copyFailed' | 'reset' | 'resetNamed' | 'basic' | 'advanced' | 'setByEnv' | 'close' | 'dismiss' | 'clear' |
    'notifications' | 'code' | 'table' | 'theme' | 'matchSystem' | 'themesCore' | 'themesOptIn' |
    'back' | 'save' | 'discard' | 'saving' | 'saved' | 'notSaved' | 'unsaved' | 'settingsFound' | 'settingsNone' |
    'timeNow' | 'faultTitle' | 'faultRetry' | 'faultDetails' |
    UIPartStringKey |
    'themesMore' | 'themeDark' | 'themeLight' | 'comfortText' | 'comfortTextNote' | 'comfortSmall' | 'comfortStandard' | 'comfortLarge' | 'comfortLarger' | 'comfortLargest' | 'comfortLines' | 'comfortTight' | 'comfortWide' | 'comfortWider' | 'comfortFont' | 'comfortFontNote' | 'comfortFontTheme' | 'comfortFontEasy' | 'comfortFontSystem' | 'comfortFontSerif' | 'comfortDensity' | 'comfortDensityNote' | 'comfortCompact' | 'comfortSpacious' | 'comfortContrast' | 'comfortSystem' | 'comfortMore' | 'comfortMotion' | 'comfortMotionNote' | 'comfortLess' | 'comfortFull' | 'comfortSolid' | 'comfortSolidNote' | 'comfortReset' | 'comfortSample' | 'comfortSampleText' |
    'themesDay' | 'themesNight' |
    'ownColour' | 'ownPick' | 'ownCode' | 'ownFirst' | 'ownSecond' | 'ownSecondNote' | 'ownWhen' | 'ownCorners' | 'ownSharp' | 'ownSoft' | 'ownBlack' | 'ownBlackNote' | 'ownForget'
    | 'galleryLabel' | 'galleryEnd' | 'galleryMoreFailed'
    | 'compareLabel' | 'compareBefore' | 'compareAfter' | 'compareSlide' | 'compareSide' | 'compareOver' | 'compareFlicker' | 'compareDifference' | 'compareAmount' | 'comparePace' | 'compareSwap' | 'compareWith' | 'compareOther'
    | 'cropLabel' | 'cropCrop' | 'cropLight' | 'cropMask' | 'cropFile' | 'cropMove' | 'cropPaint' | 'cropShape' | 'cropFree' | 'cropOriginal' | 'cropSquare' | 'cropCircle' | 'cropTurnShape' | 'cropLeft' | 'cropRight' | 'cropFlipX' | 'cropFlipY' | 'cropStraighten' | 'cropEdgeLeft' | 'cropEdgeRight' | 'cropEdgeTop' | 'cropEdgeBottom' | 'cropBright' | 'cropContrast' | 'cropColour' | 'cropWarmth' | 'cropBefore' | 'cropBrush' | 'cropLasso' | 'cropErase' | 'cropInvert' | 'cropSoft' | 'cropWidth' | 'cropHeight' | 'cropType' | 'cropQuality' | 'cropReset';

  /** The words of the optional parts. */
  type UIPartStringKey =
    | 'undo' | 'redo' | 'menu' | 'recent' | 'pickSearch' | 'pickNone' | 'commands' | 'commandsHint'
    | 'shortcuts' | 'keysPress' | 'keysNone' | 'splitBar' | 'resizeGrip' | 'lockTitle' | 'lockPin' | 'lockUser'
    | 'lockPassword' | 'lockOpen' | 'lockKeys' | 'lockDelete' | 'lockRemember' | 'lockWait' | 'lockOffline'
    | 'lockWrongPin' | 'lockWrong' | 'stageUnmute' | 'makerName' | 'makerNameHint' | 'makerHear' | 'makerHearStop' | 'makerHearLine' | 'makerDone' | 'makerZoomFace' | 'makerZoomAll' | 'makerEyeTurn' | 'makerHalf' | 'makerHalfTop' | 'makerHalfLow' | 'makerHalfWide' | 'makerHalfReset' | 'makerChestMeet' | 'makerChestMeets' | 'makerMeetLine' | 'makerMeetLeft' | 'makerMeetRight' | 'makerChestWears' | 'makerWearFollows' | 'makerWearHangs' | 'makerWearHard' | 'makerUnder' | 'makerUnderFree' | 'makerUnderNone' | 'makerUnderWorks' | 'makerChestWorn' | 'makerWornHint' | 'makerAdjustIt' | 'makerTryHere' | 'makerTryHint' | 'makerPreview' | 'makerAtRest' | 'makerTalking' | 'makerTurning' | 'makerMoving' | 'makerWillShut' | 'makerStaysShut' | 'makerBend' | 'makerKeepShut' | 'makerBentTalk' | 'makerViewed' | 'makerViewFace' | 'makerViewShoulders' | 'makerViewWaist' | 'makerViewWhole' | 'makerFrameIt' | 'makerFrameDone' | 'makerFrameAuto' | 'makerFrameHint' | 'makerFrameMove' | 'makerFrameSize' | 'makerNotOpen' | 'makerStartOver' | 'makerStartOverMore' | 'makerStartedOver' | 'makerDrop' | 'makerDropMore' | 'makerChoose' | 'makerCamera' | 'makerOther' | 'makerFinding' | 'makerLoading' | 'makerAsking' | 'makerDrawing' | 'makerStop' | 'makerTapHelp' | 'makerTapEye' | 'makerTapEye2' | 'makerTapMouth' | 'makerNoEye' | 'makerOneEye' | 'makerNoMouth' | 'makerNothing' | 'makerAdjust' | 'makerAgain' | 'makerFind' | 'makerAsk' | 'makerEye' | 'makerEyeWide' | 'makerEyeHigh' | 'makerMouth' | 'makerMouthLeft' | 'makerMouthRight' | 'makerUpper' | 'makerLower' | 'makerChin' | 'makerTryIt' | 'makerTalk' | 'makerListen' | 'makerThink' | 'makerHappy' | 'makerWorried' | 'makerLaugh' | 'makerHello' | 'makerBlinks' | 'makerTalks' | 'makerTeeth' | 'makerCutout' | 'makerCutting' | 'makerNoCutout' | 'makerOpens' | 'makerShows' | 'makerFront' | 'makerDescribe' | 'makerDescribeMore' | 'makerWithBody' | 'makerScene' | 'makerSceneHint' | 'makerDescribeHint' | 'makerMake' | 'makerCost' | 'makerCostPlan' | 'makerCostNone' | 'makerGoesTo' | 'makerGoesWords' | 'makerGo' | 'makerProvider' | 'makerMore' | 'makerAddPiece' | 'makerAddTop' | 'makerAddArms' | 'makerNoArms' | 'makerAddChest' | 'makerTapChest1' | 'makerTapChest2' | 'makerChest' | 'makerNoChest' | 'makerHow' | 'makerHowMuch' | 'makerMuchCalm' | 'makerMuchNatural' | 'makerMuchLively' | 'makerRemove' | 'makerTapShow' | 'makerTapRoot' | 'makerTapTip' | 'makerRoot' | 'makerTip' | 'makerExtra' | 'makerExtraSize' | 'makerGoes' | 'makerSways' | 'makerTwitches' | 'makerBounces' | 'makerWags' | 'makerFeels' | 'makerWaves' | 'makerHangs' | 'makerPerks' | 'makerStays' | 'makerSmoothing' | 'makerSmoothOffer' | 'makerSmoothAgain' | 'makerSmoothFailed' | 'makerSmoothNone' | 'makerFetchNets' | 'makerFetching' | 'makerLookAgain' | 'makerHelloStill' | 'makerToTalk' | 'makerConnect' | 'makerDrawnTalk' | 'makerLetTalk' | 'makerSpecial' | 'makerSpecialHint' | 'makerPhotoDrawn' | 'makerDrawingLook' | 'makerAlreadyDrawn' | 'makerKeepPhoto' | 'makerOtherLook' | 'makerStyleFilm' | 'makerStyleFlat' | 'makerStyleComic' | 'makerStyleCartoon' | 'makerStyleAnime' | 'makerStyleGouache' | 'makerStyleClay' | 'makerThenSmooth' | 'makerDrawingFaces' | 'makerStopped' | 'makerSomeOff' | 'makerOnlyNew' | 'makerNoService' | 'makerTakes' | 'makerTakesMore' | 'makerTakesSeconds' | 'makerMany' | 'makerManyPlan' | 'makerManyNone' | 'makerRetry' | 'makerGoOn' | 'makerNotFront' | 'makerService' | 'makerFaces' | 'makerFacesMore' | 'makerAllFaces' | 'makerMadeOf' | 'makerRedraw' | 'makerDrawIt' | 'makerUseAnyway' | 'makerLeaveOut' | 'makerUseAgain' | 'makerOwnPicture' | 'makerFaceOpen' | 'makerFaceWide' | 'makerFaceRound' | 'makerFaceTeeth' | 'makerFaceSmall' | 'makerFaceAjar' | 'makerFaceSoft' | 'makerFaceHalf' | 'makerFaceLaugh' | 'makerFaceShut' | 'makerFaceSmile' | 'makerFaceFrown' | 'makerFaceHappy' | 'makerFaceSad' | 'makerFaceSurprised' | 'makerFaceAngry' | 'makerFaceLeft' | 'makerFaceRight' | 'makerFaceScene' | 'makerIsEmpty' | 'makerIsWaiting' | 'makerIsDrawing' | 'makerIsChecking' | 'makerIsReady' | 'makerIsUsed' | 'makerIsDoubt' | 'makerIsOut' | 'makerIsFailed' | 'makerMuchMore' | 'makerBadHead' | 'makerBadSmall' | 'makerBadStep' | 'makerBadMore' | 'makerBadFace' | 'makerBadSame' | 'makerBadOpen' | 'makerBadRound' | 'makerBadShut' | 'makerBadTurn' | 'makerBadSide' | 'makerStillLooking' | 'makerTapEarly' | 'makerCanAsk' | 'makerNotSeen' | 'makerWhichFace' | 'makerOneFace' | 'makerWrong' | 'makerFix' | 'makerUse' | 'makerUseIn' | 'makerSave' | 'makerFileName' | 'makerNamed' | 'makerUnnamed' | 'makerUnsaved' | 'makerUnsavedIn' | 'makerUnsavedFile' | 'makerUnsavedAgain' | 'makerUnsavedEarly' | 'makerFiledOnly' | 'makerSaving' | 'makerSavedIn' | 'makerSavedHere' | 'makerSavedFile' | 'makerNotSaved' | 'makerNoAnswer' | 'makerStartAgain' | 'makerStartAgainMore' | 'makerAside' | 'makerBringBack' | 'makerNotPicture' | 'makerEmptyPicture' | 'makerCantOpen' | 'makerCantRead' | 'makerElsewhere' | 'makerNotRead' | 'makerNoPicture' | 'makerFailed' | 'sortMoved' | 'sortOnto' | 'sortOntoAt' | 'sortDropped' | 'sortKept' | 'sortNoTarget' | 'sortedUp' | 'sortedDown' | 'tableFound' | 'tableSearch' | 'tableFilter' | 'tableView' | 'tableColumns' | 'tableSortBy' | 'tableGroupBy' | 'tableNoGroups' | 'tableRows' | 'tableCompact' | 'tableComfortable' | 'tableSpacious' | 'tableCopy' | 'tableExport' | 'tableReset' | 'tableMenu' | 'tableUp' | 'tableDown' | 'tableThen' | 'tableFilterThis' | 'tableGroup' | 'tableEarlier' | 'tableLater' | 'tableFit' | 'tableHide' | 'tableMoved' | 'tableContains' | 'tableMin' | 'tableMax' | 'tableYes' | 'tableNo' | 'tableBlank' | 'tableNoFilters' | 'tableNoMatch' | 'tableEmpty' | 'tableCount' | 'tableOf' | 'tableTotal' | 'tableAll' | 'tablePick' | 'tableMore' | 'selectChoose' | 'selectCreate' | 'selectRemove' | 'selectEmpty' | 'selectFailed' | 'selectFound' | 'selectAll' | 'selectNone' | 'selectDone' | 'chartTable' | 'chartPicture' | 'chartDownload' | 'chartPng' | 'chartSvg' | 'chartCsv' | 'chartEmpty' | 'chartLoading' | 'chartFailed' | 'chartKeys' | 'chartRange' | 'chartTotal' | 'chartBonus' | 'chartTarget' | 'chartUsual' | 'chartNone' | 'chartSecond' | 'lanesCount' | 'lanesHint' | 'lanesMoved' | 'lanesTo' | 'lanesRename' | 'lanesGone' | 'lanesAdd' | 'lanesNew' | 'lanesEmpty' | 'lanesFold' | 'lanesUnfold' | 'lanesMore' | 'composerText' | 'composerFiles' | 'composerStop' | 'composerStopping' | 'composerWaits' | 'composerFailed' | 'composerBack' | 'composerUnquote' | 'composerLong' | 'composerLongFile' | 'voiceLabel' | 'voiceSpeak' | 'voiceHint' | 'voiceStop' | 'voiceDone' | 'voiceOpening' | 'voiceAsking' | 'voiceLetGo' | 'voiceAway' | 'voiceNothing' | 'voiceWorking' | 'voiceRefused' | 'voiceMissing' | 'voiceInsecure' | 'voiceBroken' | 'voiceFailed' | 'voiceEmpty' | 'voiceAgain' | 'voiceUse' | 'voiceMicrophone' | 'voiceDefault' | 'chartUp' | 'chartDown' | 'numbersChanged' | 'numbersReset' | 'numbersPresets' | 'timelinePlay' | 'timelinePause' | 'timelineTime' | 'timelineSnap' | 'timelineLoop' | 'timelineLoopStart' | 'timelineLoopEnd' | 'timelineCopy' | 'timelineDelete' | 'timelineZoomIn' | 'timelineZoomOut' | 'timelineSeconds' | 'timelineFrame' | 'timelineSpan' | 'timelineAt' | 'timelineEmpty' | 'timelineKeys' | 'timelineCopied' | 'timelineGone' | 'dateFrom' | 'dateTo' | 'dateThen' | 'dateOpen' | 'dateOpenTime' | 'dateType' | 'dateNotDay' | 'dateNotTime' | 'dateOff' | 'datePrevious' | 'dateNextPage' | 'dateFar' | 'dateWeek' | 'dateWeekShort' | 'dateLast' | 'dateNext' | 'dateTime' | 'dateHours' | 'dateMinutes' | 'dateSeconds' | 'dateHalf' | 'weekLabel' | 'weekAdd' | 'weekEvery' | 'weekWork' | 'weekEnd' | 'weekAlsoAll' | 'weekAlsoWork' | 'weekRemove' | 'weekNever' | 'weekAlways' | 'weekAllDay' | 'pickerLabel' | 'diffLabel' | 'diffCounts' | 'diffSame' | 'diffHidden' | 'diffDown' | 'diffUp' | 'diffFrom' | 'diffOldLine' | 'diffNewLine' | 'diffText' | 'diffNew' | 'diffGone' | 'diffBinary' | 'diffNoEndOld' | 'diffNoEndNew' | 'diffFiles' | 'diffView' | 'diffOne' | 'diffSide' | 'diffWrap' | 'diffPrevious' | 'diffNext' | 'diffAt' | 'diffCopyNew' | 'diffCopyOld' | 'diffCopyPatch' | 'approvalsLabel' | 'approvalNeeds' | 'approvalAsks' | 'approvalNew' | 'approvalWaiting' | 'approvalOnce' | 'approvalAlways' | 'approvalNo' | 'approvalNoWhy' | 'approvalReason' | 'approvalAllowAll' | 'approvalDenyAll' | 'approvalAllowed' | 'approvalDenied' | 'approvalExpired' | 'approvalDidAllow' | 'approvalDidAlways' | 'approvalDidDeny' | 'approvalDidExpire' | 'approvalLeft' | 'approvalFailed' | 'approvalArgs' | 'approvalCommand' | 'approvalChange' | 'reactionsLabel' | 'reactionsAdd' | 'reactionsAll' | 'reactionsYou' | 'reactionsMore' | 'reactionsWho' | 'reactionsOn' | 'reactionsOff' | 'reactionsFailed'
    | 'pickerSearch' | 'pickerAdd' | 'filesDrop' | 'filesBig' | 'filesMany' | 'filesType' | 'filesNoPlace' | 'filesFolder' | 'viewerPlay' | 'updateReady' | 'updateReload'
    | 'viewerPlayError' | 'viewerShowError' | 'viewerLoading' | 'viewerOpen' | 'viewerPlaying' | 'viewerStart' | 'viewerPause' | 'viewerPlace' | 'viewerMute' | 'viewerUnmute' | 'viewerVolume' | 'viewerSpeed' | 'viewerFull'
    | 'filesFailed' | 'filesNotSent' | 'filesRetry' | 'filesRemove' | 'logLabel' | 'logFind' | 'logLevel'
    | 'logAll' | 'logInfo' | 'logWarnings' | 'logErrors' | 'logNew' | 'logEnd' | 'jobDone' | 'jobFailed'
    | 'jobCancelled' | 'jobPaused' | 'jobUnknown' | 'linkLost' | 'linkOffline' | 'linkNow' | 'linkBack' | 'secretShow' | 'stepsNext'
    | 'stepsFinish' | 'stepsAt' | 'boardLabel' | 'boardItem' | 'boardPicked' | 'boardAdd' | 'boardCopy'
    | 'boardFront' | 'boardBack' | 'boardLock' | 'boardUnlock' | 'boardRemove' | 'boardGone' | 'framesLabel'
    | 'framesTools' | 'framesFrame' | 'framesSide' | 'framesCorner' | 'framesNew' | 'framesDraw'
    | 'framesDrawHelp' | 'framesLasso' | 'framesLassoHelp' | 'framesCut' | 'framesCutHelp' | 'framesCutMiss'
    | 'framesMerge' | 'framesMergeHelp' | 'framesApart' | 'framesEven' | 'framesEvenDone' | 'framesEvenAlready'
    | 'framesNoGap' | 'framesStraight' | 'framesHalfAcross' | 'framesHalfDown' | 'framesCopy' | 'framesRemove'
    | 'framesGone' | 'framesNothing' | 'framesBad' | 'framesCorners' | 'framesThree' | 'framesNoImage'
    | 'framesFind' | 'framesFindHelp' | 'framesFinding' | 'framesSuggest' | 'framesOptions' | 'framesSnapFrames'
    | 'framesSnapEdges' | 'framesSnapGaps' | 'framesGaps' | 'framesSketch' | 'framesGlass' | 'framesSizes'
    | 'framesTips' | 'framesTipInside' | 'framesTipSide' | 'framesTipSideClick' | 'framesTipCorner' | 'framesTipGap'
    | 'regionsLabel' | 'regionsTools' | 'regionsMove' | 'regionsRegions' | 'regionsPoint' | 'regionsLine' | 'regionsStart' | 'regionsEnd';

  /** An icon in ui-theme/icons.svg (docs/ICONS.md). */
  type UIIconName = /*@icon-names*/'plus' | 'x' | 'check' | 'pencil' | 'trash' | 'copy' | 'save' | 'download' | 'upload' | 'refresh-cw' | 'shuffle' | 'undo-2' | 'minus' | 'redo-2' | 'scissors' | 'crop' | 'combine' | 'lasso' | 'polygon' | 'columns' | 'reply' | 'search' | 'link' | 'unlink' | 'external-link' | 'pin' | 'archive' | 'tag' | 'flag' | 'eraser' | 'eye' | 'eye-off' | 'sliders-horizontal' | 'user-plus' | 'list-checks' | 'menu' | 'ellipsis' | 'ellipsis-vertical' | 'chevron-down' | 'chevron-up' | 'chevron-right' | 'chevron-left' | 'arrow-left' | 'arrow-right' | 'arrow-up' | 'arrow-down' | 'arrow-up-down' | 'grip-vertical' | 'list' | 'maximize-2' | 'info' | 'triangle-alert' | 'circle-check' | 'circle-x' | 'ban' | 'circle-question-mark' | 'bell' | 'clock' | 'history' | 'activity' | 'cloud-off' | 'settings' | 'wrench' | 'palette' | 'sun' | 'moon' | 'folder' | 'file-text' | 'book-open' | 'bookmark' | 'star' | 'git-branch' | 'clipboard-list' | 'paperclip' | 'image' | 'image-off' | 'camera' | 'message-circle' | 'messages-square' | 'mail' | 'mail-open' | 'inbox' | 'send' | 'chart-column' | 'puzzle' | 'code' | 'music' | 'target' | 'user' | 'users' | 'bot' | 'brain' | 'sparkles' | 'life-buoy' | 'lock' | 'lock-open' | 'log-out' | 'key' | 'shield' | 'shield-check' | 'shield-alert' | 'monitor' | 'smartphone' | 'terminal' | 'cpu' | 'database' | 'gauge' | 'power' | 'plug' | 'globe' | 'flask-conical' | 'zap' | 'play' | 'pause' | 'volume' | 'volume-off' | 'square' | 'mic' | 'thumbs-up' | 'thumbs-down'/*@end-icon-names*/;

  /** How emojify() draws emoji: as icons, in the text colour, or in their own colours. */
  type UIEmojiStyle = 'icon' | 'text' | 'color';

  interface UISettingController {
    /** Re-read the control and show or hide the reset button. */
    update(): void;
    destroy(): void;
  }

  interface UISettingsPageController {
    /** Open a section by id, or the section that holds the element with that id. False when there is none. */
    show(id: string, options?: { history?: boolean; focus?: boolean }): boolean;
    /** Filter every row; returns how many match. An empty string ends the search. */
    search(text: string): number;
    current(): string | null;
    destroy(): void;
  }

  interface UISaveBarController {
    /** Count the changed fields again and show or hide the bar; returns the count. */
    update(): number;
    save(): Promise<boolean>;
    discard(): void;
    /** Take the values as they stand now for the saved ones. */
    reset(): void;
    dirty(): boolean;
    destroy(): void;
  }

  interface UIComponentsApi {
    readonly version: string;
    /** Compares the release of every bundle file on the page; the ones that differ (also warned about once, at load). */
    checkBundle(): string[] | undefined;
    confirm(options: UIDialogOptions | string): Promise<boolean>;
    alert(options: UIDialogOptions | string): Promise<void>;
    prompt(options: UIPromptOptions | string): Promise<string | null>;
    /** A toast in the top layer. timeout: 4000 ms by default, 0 (until acted on or closed) with an action; the timer waits while the pointer or focus is on it. */
    toast(message: string, options?: {
      kind?: 'info' | 'success' | 'warning' | 'danger';
      timeout?: number;
      action?: { label: string; onClick?: () => void };
      close?: boolean;
    }): HTMLElement;
    /** Close a toast early (with its exit transition). */
    dismissToast(toast: HTMLElement): void;
    /** Every toast shown so far (the last 50), oldest first. */
    toastLog(): Array<{ message: string; kind: 'info' | 'success' | 'warning' | 'danger'; time: number }>;
    /** Grow a textarea with its text where CSS field-sizing is missing; a no-op where it is not. */
    autosize(textarea: HTMLTextAreaElement): { update(): void; destroy(): void };
    /** An <svg class="ui-icon"> that uses the sprite; decorative (aria-hidden) unless it has a label. */
    icon(name: UIIconName, options?: { label?: string; size?: 'sm' | 'md' | 'lg'; className?: string }): SVGSVGElement;
    /** The icon an emoji or symbol stands for ('⚙️' -> 'settings'), or null. */
    iconFor(text: string): UIIconName | null;
    /** Every icon name, in display order. */
    icons(): UIIconName[];
    /** Draw the emoji in an element's text in one style (default 'icon'); returns how many changed. */
    emojify(root: Node, style?: UIEmojiStyle): number;
    /** Copy an element's text (a .ui-copy, a code block, an input's value) or a string. Resolves true on success. */
    copy(target: Element | string): Promise<boolean>;
    /** Mark a field invalid with a message (aria-invalid, aria-describedby, announced); an empty message clears it. */
    validate(field: Element, message: string | null | undefined, options?: { focus?: boolean; announce?: boolean }): HTMLElement | null;
    /** Wire a .ui-setting row: reset-to-default, translated badges, env lock. */
    setting(row: Element, options?: { default?: string | boolean; onReset?: (control: HTMLElement, row: Element) => void }): UISettingController;
    /** Say beside a row's control what happened to it; null clears it. 'saved' clears itself. */
    settingState(row: Element, state: 'saving' | 'saved' | 'error' | null, message?: string): HTMLElement;
    /** Run a .ui-settings-page: one section at a time, search, Back on a narrow page. init() does this for every one on the page. */
    settingsPage(root: Element, options?: { hash?: boolean; onShow?: (id: string, pane: Element) => void; onClose?: () => void; close?: Element }): UISettingsPageController;
    /** Run a .ui-savebar for fields that save together. A rejected onSave keeps the changes and shows its message; false means the app showed what is wrong itself. */
    saveBar(bar: HTMLElement, options?: {
      watch?: Element;
      onSave?: (changed: HTMLElement[]) => unknown;
      onDiscard?: (changed: HTMLElement[]) => void;
      guard?: boolean;
    }): UISaveBarController;
    /** Say something politely to assistive technology; `from` (optional) places the live region inside the modal dialog that holds it. */
    announce(message: string, from?: Element | null): void;
    /** Wire copy buttons and data-default settings rows under a root (default: the document). */
    init(root?: ParentNode): void;
    /** A word by key; data-ui-str-<key> on the element or an ancestor wins. {placeholders} are filled from vars. */
    t(key: UIStringKey | (string & {}), element?: Element | null, vars?: Record<string, string | number>): string;
    strings(): Record<string, string>;
    /** Merge translated words over the table. */
    setStrings(map: Partial<Record<UIStringKey, string>> & Record<string, string>): Record<string, string>;
    resetStrings(): Record<string, string>;
    /** Fetch locales/<lang>.json next to ui-components.js and merge it; resolves true when applied. Until it is called the words follow <html lang>. */
    loadLocale(lang?: string, url?: string): Promise<boolean>;
    /** The page language (<html lang>), else the browser's. */
    locale(): string;
    formatNumber(value: number | bigint, options?: Intl.NumberFormatOptions): string;
    formatDate(value: Date | number | string, options?: Intl.DateTimeFormatOptions): string;
    /** 512 bytes, 1.5 kB, 41 GB: 1000 to the step, in the page's language. */
    fileSize(bytes: number): string;
    /** "just now", "3 minutes ago", "yesterday", then a date. <time datetime data-ui-ago> says it by itself and stays current. */
    timeAgo(date: Date | number | string): string;
    /** The two largest units: "1 hr 5 min". */
    duration(ms: number): string;
    /** A .ui-empty block: nothing here yet, and what to do about it. */
    empty(options: { icon?: UIIconName; title?: string; text?: string; action?: { label: string; onClick?: (event: Event) => void; href?: string } }): HTMLDivElement;
    /** A card that says something failed. retry adds "Try again", busy until what it returns has ended. */
    fault(options?: { title?: string; text?: string; retry?: () => unknown; details?: string | Error }): HTMLDivElement;
  }

  /** Members the optional parts add; present once ui-theme/parts/ui-<name>.js is loaded. */
  interface UIComponentsApi {
    /** What is open over the page. closeAll() first when the app locks. */
    layers: { push(layer: { node?: Element; close: () => void }): () => void; closeAll(): void; isOpen(except?: Element): boolean };
    /** The parts loaded, with their versions. */
    parts: Record<string, string>;
    /** Part layers: run close when the person goes Back; the returned function takes it off again. */
    back?: { (close: () => void): () => void; /** Runs fn once Back's entries are right. */ settled(fn: () => void): void };
    /** Part layers: follow one pointer from a press on target; returns stop. */
    drag?(target: Element, handlers: {
      filter?: (event: PointerEvent) => boolean;
      start?: (drag: UIDrag) => boolean | void;
      move?: (drag: UIDrag) => void;
      end?: (drag: UIDrag & { cancelled: boolean }) => void;
      slop?: number;
      /** True for a press that may still be a click on a link: the pointer is captured only once it has moved. */
      late?: (event: PointerEvent) => boolean;
    }): () => void;
    reducedMotion?(): boolean;
    /** Part windows. */
    windows?: {
      open(name: string): boolean;
      minimise(name: string): boolean | void;
      close(name: string, options?: { force?: boolean }): Promise<boolean>;
      layout(name: string, value?: 'float' | 'left' | 'right' | 'full'): string | null;
      attention(name: string, on: boolean): boolean;
      closeAll(): void;
      store(name: string | null): void;
      area(element: Element | null): void;
      list(): { name: string; state: 'open' | 'min' | 'closed'; layout: string | null; asleep: boolean }[];
      /** Names saved as open or minimised, for an app that makes its windows on demand. */
      saved(): string[];
      refresh(): void;
    };
    /** Less motion is wanted, on this page or in the system: for what a script moves. */
    still(): boolean;
    /** Part themes: cards to choose a theme from. */
    themes?(host: HTMLElement, options?: { /** What the cards show (default 'chat'). */ picture?: 'chat' | 'page' | ((theme: UIThemeInfo) => Node | Node[]); /** The page wears a theme while the pointer or the focus is on its card. */ try?: boolean; /** Dark and light under headings of their own. */ groups?: boolean; /** Only these, of those the app offers. */ themes?: string[]; /** Which wait behind "More themes" (default: the opt-in ones); false: none. */ more?: string[] | false; /** The card "Your own colour" (default: when the part colour is loaded). */ own?: boolean; /** The card "Match system" (default: when there is a dark and a light theme). */ system?: boolean; label?: string; onChoose?: (slug: string) => void }): { node: HTMLElement; update(): void; destroy(): void };
    /** Part colour: the settings of a theme from the person's own colour, kept on the device. */
    ownColour?: {
      (host: HTMLElement, options?: { onChange?: (from: UIColourFrom) => void }): { node: HTMLElement; destroy(): void };
      /** Make it, or change what is named, and keep it. */
      make(from: Partial<UIColourFrom>): UIOwnTheme;
      /** Choose it: dark, light, or both with the system (default: as the page is now). */
      use(way?: 'dark' | 'light' | 'auto'): void;
      /** Which way it is chosen, or null. */
      chosen(): 'dark' | 'light' | 'auto' | null;
    };
    /** Part colour: a dark and a light theme worked out from one colour, as `forgeui theme` does. */
    colourTheme?: {
      (brand: string, options?: { name?: string; second?: string | null; black?: boolean; corners?: 'sharp' | 'normal' | 'soft' }): (UIOwnTheme['themes'][number] & { tokens: Record<string, string> })[];
      css(themes: object[], brand: string, second?: string | null): string;
      own(themes: object[]): string;
      contrast(a: string, b: string): number;
      oklch(colour: string): [number, number, number];
    };
    /** Part comfort: the settings for UITheme.comfort(). In a .ui-settings of yours the rows alone. */
    comfort?(host: HTMLElement, options?: { only?: (keyof UIComfort)[]; sample?: boolean; reset?: boolean; onChange?: (now: UIComfort) => void }): { node: HTMLElement; destroy(): void };
    /** Part pages: a change of the page that slides or fades. The change runs a moment later, once the browser has its picture of the page. */
    transition?<T>(change: () => T | Promise<T>, options?: { /** Default: 'back' or 'forward' while the page answers those buttons, else 'fade'. */ type?: 'forward' | 'back' | 'fade'; /** What grows into what: an element, [before, after], or several of these by name ('picture' fills its box). A function is asked at its moment. */ shared?: UIShared | Record<string, UIShared>; /** Only this part of the page moves (default: [data-ui-view]). */ within?: HTMLElement }): { /** What the change returned. */ changed: Promise<Awaited<T>>; finished: Promise<void>; skip(): void };
    /** Part update. */
    updates?(options: { worker?: string; scope?: string; version?: string; every?: number; onReady?: (updates: { ready: boolean; check(): Promise<void>; reload(): void }) => boolean | void }): { ready: boolean; check(): Promise<void>; reload(): void };
    /** Part viewer. */
    viewer?(options: { items: (string | UIViewerItem)[]; index?: number; actions?: UIViewerAction[] | ((data: any, item: UIViewerItem) => UIViewerAction[]); onAction?: (id: string, data: unknown, item: UIViewerItem) => unknown; /** What it grows out of and goes back into (with the part pages). */ origin?: (item: UIViewerItem, index: number) => Element | null; onShow?: (index: number, item: UIViewerItem) => void; onClose?: (index: number, item: UIViewerItem) => void; /** The words of the button on a video the browser will not start (default true); false: no button by itself. */ unmute?: boolean | string }): (HTMLDialogElement & { /** Close it, at once. */ dismiss(): void; /** More at the end, while it is open. */ add(items: string | UIViewerItem | (string | UIViewerItem)[]): void; update(which: number | string, more: Partial<UIViewerItem>): boolean; /** Show the button (a tap runs retry, or plays the video), or with false take it away. */ blocked(retry?: (() => unknown) | false): HTMLDialogElement; on(type: 'blocked', fn: (state: { blocked: boolean }) => void): () => void }) | null;
    /** Part gallery: a grid of pictures, videos and other files. */
    gallery?: { <Item extends UIGalleryItem = UIGalleryItem>(host: HTMLElement, options?: UIGalleryOptions<Item>): UIGallery<Item>; of(host: Element): UIGallery | undefined };
    /** Part compare: two pictures, or two videos in step. */
    compare?: { (host: HTMLElement, options?: UICompareOptions): UICompare; /** Over the whole screen. */ open(options: UICompareOptions & { onClose?: () => void }): HTMLDialogElement & { compare: UICompare; dismiss(): void }; of(host: Element): UICompare | undefined; fits(a: UICompareItem, b: UICompareItem): boolean };
    /** Part crop: cut, turn, light and mask of a picture. */
    crop?: { (host: HTMLElement, options: UICropOptions): UICrop; /** Over the whole screen; null when it was left. */ open(options: UICropOptions & { title?: string; done?: string; /** The dialog waits for it, and stays when it fails. */ onDone?: (result: UICropResult) => unknown }): Promise<UICropResult | null>; of(host: Element): UICrop | undefined };
    /** For parts of your own: an element from a tag, attributes (`class`, `text`, `on`), and children; text is never read as HTML. */
    node?(tag: string, attributes?: Record<string, unknown> | null, ...children: unknown[]): HTMLElement;
    /** Whether an address may go into a link or a picture (no javascript: and the like). */
    safeUrl?(address: string): boolean;
    /** Something remembered in this browser under a name; storage that is blocked is no error. */
    keep?(name: string): { get(): any; set(value: unknown): void };
    /** Part menus: a menu made from a list. */
    menu?: {
      (items: (UIMenuItem | '-' | { heading: string })[], options?: { at?: Element | { x: number; y: number }; /** Beside at instead of below: start is left, right in RTL. */ side?: 'start' | 'end'; /** At the bottom of the screen; 'phone': only on a small touch screen. */ sheet?: boolean | 'phone'; label?: string; /** For the menu's own element. */ id?: string; className?: string; onClose?: () => void }): { node: HTMLElement; close(): void };
      /** The menu open now, or null. The document hears ui-menu as one opens or closes. */
      readonly current: { node: HTMLElement; close(): void } | null;
    };
    /** Part menus: right click, long press and the menu key. items gets the event and what was pressed; returns a function that takes it off. */
    contextMenu?(target: Element, items: UIMenuList | ((event: Event, on: Element) => UIMenuList | null | undefined), options?: { label?: string; native?: string | false; sheet?: boolean | 'phone' }): () => void;
    /** Part menus: a searchable list; resolves with the item chosen, or null. */
    pick?(options: { items?: UIPickItem[]; value?: unknown; label?: string; placeholder?: string; source?: (query: string) => UIPickItem[] | Promise<UIPickItem[]> }): Promise<UIPickItem | null>;
    /** Part menus: the app's commands, their keys and the palette. */
    commands?: {
      add(command: UICommand | UICommand[]): () => void;
      run(id: string): boolean;
      list(): { id: string; label: string; group?: string; keys: string[] | null }[];
      keys(id: string, keys: string | string[] | null): boolean;
      /** Keys as people read them: 'mod+k' is Ctrl+K, or Command+K on a Mac. */
      show(keys: string): string;
      open(options?: { source?: (query: string) => UIPickItem[] | Promise<UIPickItem[]>; label?: string; placeholder?: string; recent?: boolean | number }): Promise<string | null>;
      help(): HTMLDialogElement;
      standard(options?: { palette?: string; help?: string; recent?: boolean | number; source?: (query: string) => UIPickItem[] | Promise<UIPickItem[]> }): () => void;
      field(field: HTMLElement, options?: { value?: string; onChange?: (keys: string) => void }): { value: string; set(keys: string): void };
    };
    /** Part panes: two panes and a divider people drag. */
    split?(root: HTMLElement, options?: { name?: string; size?: number; min?: number; max?: number; side?: 'start' | 'end' | 'top' | 'bottom'; rest?: number; fold?: boolean; narrow?: number }): { readonly size: number; readonly folded: boolean; readonly narrow: boolean; set(px: number): void; fold(on?: boolean): void; reset(): void; show(which: 'start' | 'end'): void; update(): void; destroy(): void };
    /** Part panes: a dialog or panel people resize, remembered under its name. */
    resizable?(element: HTMLElement, options?: { name?: string; minWidth?: number; minHeight?: number; centred?: boolean; edges?: string[] }): { readonly size: { width: number; height: number } | null; set(width: number, height: number): void; reset(): void; full(on?: boolean): void; destroy(): void };
    /** Part lock: the PIN or password page. It only asks: the server has to keep the data back (docs/parts/lock.md). */
    lock?: {
      (options: { verify: (secret: string, extra: { remember: boolean; user?: string }) => UIUnlock | boolean | Promise<UIUnlock | boolean>; kind?: 'pin' | 'password'; length?: number; title?: string; hint?: string; icon?: UIIconName; user?: string; userField?: boolean | string; userOptional?: boolean; people?: { id: string; name: string; picture?: string; icon?: UIIconName; length?: number; free?: boolean }[]; save?: boolean; openLabel?: string; remember?: boolean | string; cancel?: boolean | string; onCancel?: () => void; mount?: Element; onUnlock?: (result: UIUnlock) => void }): { node: HTMLElement; closed: Promise<UIUnlock>; readonly locked: boolean; unlock(): void };
      server(url: string, options?: { headers?: Record<string, string>; field?: string; userField?: string }): (secret: string, extra: { remember: boolean; user?: string }) => Promise<UIUnlock>;
    };
    /** Part lock: runs onLock when nobody did anything in any tab for that long. */
    autoLock?(options: { minutes: number; onLock: () => void; busy?: () => boolean; name?: string }): { start(): void; stop(): void; touch(): void; now(): void };
    /** Part lists: a list people put in order by dragging or with keys. */
    sortable?(list: HTMLElement, options?: { items?: string; handle?: string; grip?: string; group?: string; id?: (element: Element) => string; name?: (element: Element) => string; filter?: (element: Element, list: Element) => boolean; selected?: (element: Element) => Iterable<Element>; image?: (element: Element, all: Element[]) => Element | null; onto?: string; onDrop?: (drop: { item: Element; id: string; items: Element[]; ids: string[]; from: Element; target: Element }) => void | Promise<unknown>; onChange?: (change: { item: Element; id: string; items: Element[]; ids: string[]; from: Element; to: Element; oldIndex: number; index: number; order: string[] }) => void }): { order(): string[]; readonly dragging: boolean; move(item: Element | string, index: number): void; destroy(): void };
    /** Part lists: a table that sorts, filters and hides columns. Part tables: all of the options. */
    table?: {
      <Row = any>(place: HTMLElement, options?: UITableOptions<Row>): UITable<Row>;
      of(place: HTMLElement): UITable | null;
    };
    /** Part layers: something opened at a button: beside it, on a phone a sheet from below. */
    panel?: {
      (at: Element, options: { content: Node | (Node | null)[]; label?: string; title?: string; className?: string; sheet?: boolean; above?: boolean; match?: boolean; focus?: HTMLElement | null; back?: HTMLElement; onClose?: () => void }): UIPanel;
      /** Whether this is a small touch screen, where it is a sheet. */
      phone(): boolean;
    };
    /** Part select: a drop-down made from a native field, which keeps the value. */
    select?(field: HTMLSelectElement | HTMLInputElement, options?: UISelectOptions): UISelect;
    /** Part dates: a field for a day, a time, both, a month or a week, over the browser's own, which keeps the value. */
    date?: {
      (input: HTMLInputElement, options?: UIDateOptions & { onChange?: (value: string) => void; value?: string; weeks?: boolean }): UIDateField<string>;
      /** A value as people of the page's language write it. */
      text(kind: UIDateKind, value: string, locale?: string): string;
      /** What was typed as a value; '' when it is none. */
      read(kind: UIDateKind, text: string, locale?: string): string;
      span(name: string, locale?: string): { label: string; from: string; to: string } | null;
    };
    /** Part dates: a first and a last day, two <input type="date">. */
    dateRange?(from: HTMLInputElement, to: HTMLInputElement, options?: UIDateOptions & { months?: number; onChange?: (from: string, to: string) => void }): UIDateField<[string, string]>;
    /** Part dates: a calendar in the page. */
    calendar?(host: HTMLElement | null, options?: { value?: string | [string, string]; kind?: 'date' | 'month' | 'week'; months?: number; min?: string; max?: string; off?: (day: string) => boolean; mark?: UIDateMark; weeks?: boolean; first?: number; locale?: string; onPick?: (value: string) => void }): { node: HTMLElement; value: string; show(day?: string): void; update(): void; focus(): void; destroy(): void };
    /** Part dates: the hours of a week, painted. */
    week?: {
      (where: HTMLElement, options?: { value?: UIWeekHours; step?: number; from?: string; to?: string; quick?: boolean; readOnly?: boolean; first?: number; locale?: string; label?: string; onChange?: (value: UIWeekHours) => void }): { node: HTMLElement; value: UIWeekHours; readonly text: string; undo(): void; redo(): void; destroy(): void };
      text(value: UIWeekHours, locale?: string): string;
      now(value: UIWeekHours, when?: Date): boolean;
    };
    /** Part layers: for a part of your own that draws something in place of a native field. */
    standIn?: {
      (native: HTMLSelectElement | HTMLInputElement, options: { box: HTMLElement | null; field: HTMLElement; under: string; full?: boolean; empty?: UIStringKey; key: (event: KeyboardEvent) => void; gone: () => void }): { mirror(): void; name(): string; release(): void };
      hear(native: HTMLElement, props: string[], changed: () => void, also?: Node | null): () => void;
      nameOf(native: HTMLElement): { text: string; by?: string };
    };
    /** Part charts: numbers drawn as bars, lines, rings, gauges and maps of heat, into an element or in the place of a table. */
    chart?(host: HTMLElement, options?: UIChartOptions): UIChart;
    /** Part numbers: rows of numbers to set, each with a slider, a field and a way back to its default. */
    numbers?(host: HTMLElement, options?: UINumbersOptions): UINumbers;
    /** Part trace: a small graph of values while they change, one to four curves over time. */
    trace?(host: HTMLElement, options?: UITraceOptions): UITrace;
    /** Part timeline: rows of events over time to drag, resize, copy and delete, with a playhead, a loop range and zoom. The app plays. */
    timeline?: { (host: HTMLElement, options?: UITimelineOptions): UITimeline; sums: { steps(pps: number, rate: number): { major: number; minor: number }; near(time: number, marks: number[], reach: number): number | null; onFrame(seconds: number, rate: number): number; fresh(id: string | number, taken: Set<string>): string } };
    /** Part picker: the bar to choose a character, a voice, a model or an account with. */
    picker?(host: HTMLElement, options: { items: UIPickerItem[]; value?: string | number | null; label?: string; name?: string; size?: 'sm' | 'md' | 'lg'; orientation?: 'horizontal' | 'vertical' | 'grid'; /** true, or the headings in their order: those stand also with nothing in them. */ groups?: boolean | string[]; face?: (item: UIPickerItem) => Node | null | undefined; dot?: (item: UIPickerItem) => Node | null | undefined; order?: boolean | 'keep'; tab?: 'one' | 'each'; search?: boolean | 'auto'; recent?: number; addLabel?: string; addTile?: 'start' | 'end'; /** The group the tile stands in. */ addGroup?: string; add?: () => void; menu?: (item: UIPickerItem) => UIMenuList; onPick?: (item: UIPickerItem, before: string | number | undefined) => void; onOrder?: (ids: (string | number)[]) => void }): { /** null: nothing chosen. */ value: string | number | null; items: UIPickerItem[]; update(id: string | number, change: Partial<UIPickerItem>): void; next(by?: number): void; orientation: 'horizontal' | 'vertical' | 'grid'; search(): Promise<void>; destroy(): void };
    /** Part files: files dropped, pasted or chosen. */
    dropZone?(zone: HTMLElement | null, options?: { accept?: string; strict?: boolean; multiple?: boolean; maxSize?: number | ((file: File) => number); pasteAccept?: string; maxFiles?: number; page?: boolean; paste?: boolean | Element; button?: Element; /** A dialog of the app's own, in place of the browser's. */ choose?: () => void; targets?: UIDropTarget[] | ((drag: UIDropDrag) => (UIDropTarget | false | null | undefined)[] | null | undefined); /** A line over the areas. */ hint?: string | ((drag: UIDropDrag) => string); onFiles?: (files: File[], target?: string) => void; onRefused?: (list: { file: File; why: 'type' | 'size' | 'count' | 'target' }[]) => void }): { choose(): void; take(files: Iterable<File>, target?: string): void; disabled: boolean; destroy(): void };
    /** Part files: what waits to be sent. */
    attachments?(tray: HTMLElement, options?: { maxFiles?: number; send?: (file: File, on: { progress(part: number): void; signal: AbortSignal }) => unknown; onChange?: (items: UIAttachment[]) => void; thumbs?: boolean | 'films' | (() => boolean | 'films'); failed?: string | ((error: unknown, file: File) => string | false); retry?: string; /** An element of your own for a file, made anew when it changes. */ chip?: (item: UIAttachment, on: { remove(): void; again(): void }) => HTMLElement; /** Somebody took it away. */ onRemove?: (item: UIAttachment) => void }): { add(files: Iterable<File>): void; have(files: Iterable<{ name: string; size?: number; type?: string; url?: string; result?: unknown }>): void; remove(id: number): void; clear(): void; /** Asks `thumbs` again. */ refresh(): void; destroy(): void; readonly items: UIAttachment[]; readonly busy: boolean };
    /** Part files: a file dropped outside every zone no longer replaces the page. Returns what undoes it. */
    dropGuard?(options?: { /** There a dragged link is stopped too: an element, a selector, or true for the page. */ links?: Element | string | boolean | null }): () => void;
    /** Part live: a log that follows its end until the person scrolls up. */
    logView?(host: HTMLElement, options?: { max?: number; label?: string; wrap?: boolean; levels?: boolean }): { add(text: string | { text: string; level?: string }[], level?: 'debug' | 'info' | 'warning' | 'error'): void; clear(): void; text(): string; readonly following: boolean; flush(): void; destroy(): void };
    /** Part live: running work with its progress. */
    jobs?(host: HTMLElement, options?: { onCancel?: (id: string) => void; onRetry?: (id: string) => void; actions?: UIJobAction[] | ((id: string, job: UIJob) => UIJobAction[]); onAction?: (actionId: string, jobId: string, job: UIJob) => void }): { set(id: string, job: UIJob): void; get(id: string): UIJob | null; remove(id: string): void; clear(): void; readonly running: number };
    /** Part live: again after 1, 2, 4 and up to 30 seconds. */
    retry?<T>(run: () => Promise<T>, options?: { tries?: number; signal?: AbortSignal; when?: (error: unknown) => boolean; pause?: (n: number) => number }): Promise<T>;
    /** Part live: what to do and say when the connection drops. connect resolves true when it stands. */
    connection?(options: { connect: () => boolean | Promise<boolean>; after?: number; banner?: boolean; host?: Element; onState?: (state: string) => void }): { up(): void; lost(): void; now(): void; readonly state: string; destroy(): void };
    /** Part waits: what to show while something takes time. */
    wait?(host: HTMLElement, options?: UIWaitOptions): UIWait;
    waiting?<T>(host: HTMLElement, work: Promise<T> | ((on: { wait: UIWait; signal: AbortSignal }) => T | Promise<T>), options?: UIWaitOptions & { failed?: string }): Promise<T>;
    waitMark?(state?: UIWaitState): HTMLElement & { uiState(state: UIWaitState): void };
    /** Part chat: a conversation with a model. */
    chat?(host: HTMLElement, options?: UIChatOptions): UIChat;
    /** Part chat: keeps the end in view until the person scrolls up. */
    followEnd?(scroller: HTMLElement, options?: { jump?: boolean; near?: number; onFollow?: (following: boolean) => void }): UIFollow;
    /** Part markdown: the text of a message. With the part chat alone: plain Markdown, set(text, open) only. */
    markdown?: UIMarkdownPart;
    /** Part thinking: a reply taken apart into reasoning, tools and answer. */
    splitThinking?: { (text: string, options?: { open?: boolean; markers?: UIThinkingMarker[]; onProblem?: (p: { marker: UIThinkingMarker; message: string }) => void }): UITextPiece[]; readonly markers: UIThinkingMarker[] };
    /** Part thinking: the box the reasoning is shown in. */
    thinkingBox?(options?: { open?: boolean; write?: (element: HTMLElement, text: string, live: boolean) => void }): { el: HTMLElement; set(now: UIThinkingStats & { text: string; state?: 'live' | 'done' | 'stopped' | 'failed'; only?: boolean }): void; say(): void; destroy(): void };
    /** Part chat: keeps what was typed and not sent. */
    draft?(field: HTMLTextAreaElement | HTMLInputElement, key: string): { save(): void; clear(): void; readonly kept: boolean; destroy(): void };
    /** Part forms: a field for a key or password: hidden, shown for a moment, copied. */
    secret?(input: HTMLInputElement, options?: { copy?: boolean; hideAfter?: number }): { show(): void; hide(): void; destroy(): void };
    /** Part forms: a form in steps, one fieldset[data-step] at a time. */
    steps?(form: HTMLFormElement, options?: { check?: (step: string, form: HTMLFormElement) => boolean | Promise<boolean>; skip?: (step: string) => boolean; onStep?: (n: number) => void; finish?: string; jump?: boolean | 'all'; onFinish?: (data: FormData, form: HTMLFormElement) => void | Promise<void> }): { go(n: number): void; next(): void; back(): void; readonly step: number; readonly total: number; update(): void; destroy(): void };
    /** Part board: things to arrange by hand. */
    board?(host: HTMLElement, options: UIBoardOptions): UIBoard;
    /** Part voice: a microphone button; the words go into a composer, a field, or to onText. */
    voice?: UIVoiceMaker;
    /** Part maths: formulas in TeX. */
    maths?: { (host: HTMLElement, tex: string, options?: { block?: boolean }): UIMaths; element(tex: string, block?: boolean, more?: { raw?: string; undrawn?: boolean; meanwhile?: Node | (Node | string)[] }): HTMLElement; source(formula: HTMLElement): string; from: string };
    /** Part reactions: the emoji under a message. */
    reactions?: { (host: HTMLElement, options?: UIReactionsOptions): UIReactions; of(host: HTMLElement): UIReactions | null };
    /** Part approvals: what an agent wants to do, for a person to allow. */
    approvals?: { (host: HTMLElement, options?: UIApprovalsOptions): UIApprovals; of(host: HTMLElement): UIApprovals | null };
    /** Part diff: what changed between two texts or in a patch. */
    diff?: { (host: HTMLElement, options?: UIDiffOptions): UIDiff; of(host: HTMLElement): UIDiff | null; sums: any };
    /** Part composer: the box a message is written in. */
    composer?: { (host: HTMLElement, options?: UIComposerOptions): UIComposer; of(host: HTMLElement): UIComposer | null };
    /** Part lanes: columns of cards. */
    lanes?: { (host: HTMLElement, options?: UILanesOptions): UILanes; of(host: HTMLElement): UILanes | null };
    /** Part motion: a movement for any character, made with sliders and a time line. */
    motion?: UIMotionPart;
    /** Part stage: a character in a circle that listens, thinks and talks. */
    stage?: UIStageMaker;
    /** Part lips: mouth shapes read from the voice itself. */
    lips?: { (options: { from: string }): UILips; create(options: { from: string }): UILips; readonly files: string[]; readonly feel: Record<string, unknown>; load(url: string): Promise<unknown> };
    /** Part hearing: mouth shapes heard in a voice by a small network. */
    hearing?: { (options: UIHearingOptions): UIHearing; create(options: UIHearingOptions): UIHearing; readonly files: string[]; readonly feel: Record<string, unknown> };
    maker?: UIMakerPart;
    painter?: UIPainterPart;
    /** Part talk: characters say a script, saved as a video. */
    talk?: { (host: HTMLElement, options: UITalkOptions): UITalk; create(host: HTMLElement, options: UITalkOptions): UITalk; parse(script: string, names?: string[] | null): { who: string; text: string; does: { who: string; what: string; at: number }[] }[]; words: Record<string, string>; answers: Record<string, string> };
    /** Part finder: the face in a picture, found in the browser. */
    finder?: { (options: { from: string; pets?: string }): UIFinder; create(options: { from: string; pets?: string }): UIFinder };
    /** Part frames: mark the panels of a page or the parts of a picture. */
    frames?(host: HTMLElement, options: UIFramesOptions): UIFrames;
    /** Part regions: paint the regions of a picture, and place points and lines on it. */
    regions?(host: HTMLElement, options?: UIRegionsOptions): UIRegions;
  }

  /** What a column can be filtered by. */
  type UITableFilter = { text?: string } | { min?: number | null; max?: number | null } | { from?: string; to?: string } | { in?: (string | number | boolean)[] };
  interface UITableColumn<Row = any> {
    key: string; label?: string; type?: 'text' | 'number' | 'date' | 'choice' | 'switch';
    value?: (row: Row) => unknown; show?: (row: Row, value: any) => Node | string | null | undefined; text?: (row: Row) => string; set?: (row: Row, value: any) => void;
    format?: Intl.NumberFormatOptions | Intl.DateTimeFormatOptions; choices?: (string | number | { value: string | number; label: string; icon?: UIIconName; hint?: string })[];
    sort?: boolean; first?: 'desc'; filter?: boolean | 'text' | 'number' | 'date' | 'choice' | 'switch'; total?: 'sum' | 'mean' | 'min' | 'max' | 'count' | ((rows: Row[]) => string);
    /** True, or attributes for the field. */
    edit?: boolean | Record<string, unknown>; always?: boolean; hidden?: boolean; width?: number; align?: 'start' | 'end'; className?: string; hint?: string;
  }
  interface UITableState { sort: { key: string; way: 1 | -1 }[]; filters: Record<string, UITableFilter>; order: string[]; hidden: string[]; widths: Record<string, number>; group: string; density: string }
  interface UITableQuery { offset: number; limit: number; sort: { key: string; way: 'asc' | 'desc' }[]; filters: Record<string, UITableFilter>; search: string; signal: AbortSignal }
  interface UITableAction<Row = any> { label: string; icon?: UIIconName; danger?: boolean; disabled?: boolean; run: (rows: Row[], table: UITable<Row>) => void }
  interface UITableOptions<Row = any> {
    name?: string; columns?: (string | UITableColumn<Row>)[]; rows?: Row[] | Promise<Row[]> | (() => Row[] | Promise<Row[]>);
    source?: (query: UITableQuery) => Promise<{ rows: Row[]; total: number; totals?: Record<string, unknown> } | Row[]>;
    id?: string | ((row: Row) => string | number); filter?: string | HTMLInputElement; tools?: boolean; toolbar?: Node | Node[];
    sort?: string | { key: string; way?: 'asc' | 'desc' } | { key: string; way?: 'asc' | 'desc' }[]; group?: string | ((row: Row) => string);
    sticky?: 'head' | 'both' | false; height?: number | string; density?: 'compact' | 'comfortable' | 'spacious'; phone?: 'cards' | 'scroll';
    select?: boolean | 'one'; actions?: UITableAction<Row>[] | ((rows: Row[]) => UITableAction<Row>[]); onSelect?: (rows: Row[]) => void;
    expand?: (row: Row, cell: HTMLElement) => Node | string | void | Promise<Node | string>; onOpen?: (row: Row, event: Event) => void;
    /** False, a text or an error: not saved, and said at the cell. */
    onEdit?: (row: Row, key: string, value: any) => boolean | string | void | Promise<boolean | string | void>;
    onState?: (state: UITableState) => void; rowClass?: (row: Row) => string; empty?: string | Node | { icon?: UIIconName; title?: string; text?: string; action?: { label: string; onClick?: () => void; href?: string } };
  }
  interface UITable<Row = any> {
    sort(column: string | number, way?: 'asc' | 'desc'): void; update(id?: string | number): number; show(column: string, on: boolean): void; columns(): UIMenuItem[]; destroy(): void;
    readonly node: HTMLElement; rows: Row[]; readonly shown: Row[]; selected: Row[]; state: UITableState;
    filter(column: string, filter: UITableFilter | null): void; group(key: string | ((row: Row) => string)): void; expand(id: string | number, on?: boolean): void; edit(id: string | number, column: string): void;
    reload(): void; loading(): void; fail(why?: Error | { title?: string; text?: string; details?: unknown; retry?: () => unknown }): void; reset(): void;
    csv(): Promise<string>; copy(): Promise<boolean>; export(file?: string): Promise<void>;
  }
  type UIDateKind = 'date' | 'time' | 'datetime-local' | 'month' | 'week';
  type UIDateMark = (day: string) => { label?: string; tone?: 'success' | 'warning' | 'danger' | 'info' } | null | undefined | false;
  interface UIDateOptions {
    /** Days not to be had: weekdays (1 is Monday), days, or a function. */
    off?: (string | number)[] | ((day: string) => boolean);
    presets?: (string | { label: string; value: string | [string, string] | (() => string | [string, string]) })[];
    mark?: UIDateMark;
    clear?: boolean;
    first?: number;
    locale?: string;
  }
  interface UIDateField<T> { readonly node: HTMLElement; value: T; open(): void; close(): void; update(): void; destroy(): void }
  /** '24:00' is the end of a day. */
  type UIWeekHours = Partial<Record<'mon' | 'tue' | 'wed' | 'thu' | 'fri' | 'sat' | 'sun', [string, string][]>>;
  interface UIPanel { node: HTMLElement; readonly sheet: boolean; readonly open: boolean; place(): void; close(): void }
  /** A place in the theme's series (1, 2, …), a status, 'muted', a token ('--accent') or any CSS colour. */
  type UIChartColor = number | string;
  type UIChartValue = number | null | undefined;
  /** The second figure of a bar: a change as a part (0.12 is 12% up), a text, or a text with its way and colour; or several. */
  type UIChartFigure = number | string | { text: string; way?: 'up' | 'down'; color?: UIChartColor };
  type UIChartSecond = UIChartFigure | UIChartFigure[] | null | undefined;
  interface UIChartSeries {
    name?: string; values: UIChartValue[]; color?: UIChartColor; type?: 'bar' | 'line' | 'area'; dash?: boolean;
    /** Points on top of the value: a hashed piece at the end of the bar. */
    bonus?: UIChartValue[]; bonusName?: string;
    /** From and to of what is usual, for each value or one pair for all. */
    range?: ([number, number] | null)[] | [number, number]; rangeName?: string;
    target?: UIChartValue[] | number; targetName?: string; second?: UIChartSecond[]; secondName?: string; good?: 'up' | 'down' | 'none'; colors?: (UIChartColor | null | undefined)[];
  }
  type UIChartData = number | string | UIChartValue[] | [string | number | Date, ...UIChartValue[]][] | Record<string, UIChartValue> | Map<string, UIChartValue>
    | { label?: string | number | Date; value?: UIChartValue; x?: string | number | Date; y?: UIChartValue; bonus?: UIChartValue; range?: [number, number]; target?: number; second?: UIChartSecond; color?: UIChartColor }[]
    | (UIChartSeries & { labels?: (string | number | Date)[] }) | { labels?: (string | number | Date)[]; series: (UIChartSeries | UIChartValue[])[] };
  interface UIChartLevel { from: number; color: UIChartColor; label?: string }
  interface UIChartPick { index: number; label: string | number | Date; title: string; rows: { name: string; value: string }[] }
  interface UIChartOptions {
    type?: 'bar' | 'line' | 'area' | 'spark' | 'gauge' | 'meter' | 'stat' | 'donut' | 'heatmap' | 'calendar';
    data?: UIChartData | null | Promise<UIChartData | null> | (() => UIChartData | null | Promise<UIChartData | null>);
    title?: string; note?: string; label?: string; unit?: string; labels?: (string | number)[]; names?: string[]; labelName?: string; file?: string;
    format?: Intl.NumberFormatOptions | ((value: number) => string); labelFormat?: (label: string | number | Date, index: number, short: boolean) => string;
    height?: number; color?: UIChartColor; horizontal?: boolean; stacked?: boolean; smooth?: boolean; points?: boolean | number[];
    values?: boolean | ((index: number, value: number | null, series: string) => boolean);
    min?: number; max?: number; zero?: boolean; marks?: (number | { value: number; label?: string; color?: UIChartColor })[]; bands?: { from?: string | number; to?: string | number; label?: string }[];
    bonusName?: string; rangeName?: string; targetName?: string; secondName?: string; legend?: boolean; hidden?: string[]; actions?: boolean; keys?: boolean; empty?: string; failed?: string;
    /** gauge, meter */ value?: number | string; levels?: UIChartLevel[]; target?: number; text?: string;
    /** stat, second figures */ good?: 'up' | 'down' | 'none'; /** stat */ delta?: number | string; deltaFormat?: Intl.NumberFormatOptions; spark?: 'line' | 'area' | 'bar';
    /** donut */ center?: string;
    /** heatmap, calendar */ steps?: number[]; diverging?: boolean; year?: number; from?: string | Date; to?: string | Date; cell?: number; gaps?: boolean;
    onPick?: (value: UIChartPick) => void; onHide?: (names: string[]) => void;
  }
  interface UINumbersRow { name: string; label?: string; min?: number; max?: number; step?: number; value?: number; default?: number; unit?: string; hint?: string; disabled?: boolean }
  interface UINumbersGroup { group: string; open?: boolean; rows: UINumbersRow[] }
  interface UINumbersOptions {
    rows?: Array<UINumbersRow | UINumbersGroup>; presets?: Array<{ label: string; values: Record<string, number> }>; label?: string;
    /** Every new value; `done` is false while a slider is dragged or a number typed, true at the end. */
    onChange?: (name: string, value: number, done: boolean) => void;
  }
  interface UINumbers { readonly node: HTMLElement; values(values?: Record<string, number>): Record<string, number>; disable(name: string, on?: boolean): void; disable(on?: boolean): void; destroy(): void }
  interface UITraceOptions { label?: string; curves?: string[]; span?: number; target?: number | [number, number] }
  interface UITrace {
    readonly node: HTMLElement; push(time: number, values: number | null | Array<number | null>): void; set(times: number[], values: Array<number | null> | Array<Array<number | null>>): void;
    now(time?: number | null): void; target(from?: number | null, to?: number): void; clear(): void; destroy(): void;
  }
  interface UITimelineRow { id: string | number; name?: string }
  /** A span has `end` after `start`; without it the event is a point in time. Seconds. Anything else in it is kept and handed back. */
  interface UITimelineEvent { id?: string | number; row: string | number; start: number; end?: number; name?: string; kind?: string; [more: string]: unknown }
  interface UITimelineOptions {
    /** Seconds; 10 where left out. */ length?: number; /** Frames a second; 30 where left out. */ rate?: number;
    rows?: UITimelineRow[]; events?: UITimelineEvent[]; /** The kinds in the order of their colours; left out, as they come. */ kinds?: string[]; label?: string;
    /** After every change a person made: all events. */ onChange?: (events: UITimelineEvent[]) => void;
    /** While a person moves the playhead. */ onTime?: (seconds: number) => void;
    /** The play button was pressed; the app plays. */ onPlay?: (playing: boolean) => void;
    /** The loop range a person set, or null when it was switched off. */ onLoop?: (range: [number, number] | null) => void;
  }
  interface UITimeline {
    readonly node: HTMLElement; time(seconds?: number): number; playing(on?: boolean): boolean; loop(range?: [number, number] | null): [number, number] | null;
    events(list?: UITimelineEvent[]): UITimelineEvent[]; set(next: { length?: number; rate?: number; rows?: UITimelineRow[]; events?: UITimelineEvent[] }): UITimeline; destroy(): void;
  }
  interface UIChart {
    data: UIChartData | null | undefined; hidden: string[]; table: boolean; readonly state: '' | 'loading' | 'ready' | 'empty' | 'failed'; readonly host: HTMLElement;
    update(data?: UIChartOptions['data'], options?: UIChartOptions): Promise<void>; set(options: UIChartOptions): Promise<void>; redraw(): void; destroy(): void;
    svg(): string | null; png(scale?: number): Promise<Blob>; csv(): string; download(kind: 'png' | 'svg' | 'csv'): Promise<void>;
  }
  interface UISelectItem { value: string | number; label?: string; hint?: string; icon?: UIIconName | Node; image?: string; picture?: (item: UISelectItem) => Node; badge?: string | number; group?: string; disabled?: boolean; words?: string; [more: string]: unknown }
  /** `more`: there are further pages, asked for as the list is scrolled. */
  type UISelectAnswer = (UISelectItem | string | number)[] | { items: (UISelectItem | string | number)[]; more?: boolean };
  interface UISelectOptions {
    items?: (UISelectItem | string | number)[];
    value?: string | number | null | (string | number)[];
    /** The choices for what was typed. */
    source?: (query: string, on: { signal: AbortSignal; page: number; count: number }) => UISelectAnswer | Promise<UISelectAnswer>;
    search?: boolean | 'auto';
    clear?: boolean;
    /** What was typed can be added; a function may ask a server first. */
    create?: boolean | ((text: string) => UISelectItem | string | null | undefined | false | Promise<UISelectItem | string | null | undefined | false>);
    placeholder?: string;
    all?: boolean;
  }
  interface UISelect { readonly node: HTMLElement; value: string | string[]; items: UISelectItem[]; readonly chosen: UISelectItem[]; open(): void; close(): void; update(): void; destroy(): void }

  type UIStageState = 'idle' | 'listening' | 'thinking' | 'talking' | 'working' | 'error';
  /** A character package; see docs/RIGS.md. */
  interface UIRig { format: 'forge-rig'; version: number; size: [number, number]; parts: Array<Record<string, unknown>>; name?: string; images?: Record<string, string>; clips?: Record<string, unknown>; /** The whole picture in a frame, for a stage that names no shape. */ shape?: 'full'; /** What a named view shows, where somebody set it. */ views?: Partial<Record<'face' | 'shoulders' | 'waist' | 'whole', { x: number; y: number; w: number }>>; [more: string]: unknown }
  type UIStageSound = HTMLMediaElement | AudioNode | MediaStream | (() => number);
  type UISceneLoop = { kind?: 'drift' | 'sway' | 'pulse'; seconds?: number; from?: number };
  interface UIScene { format: 'forge-scene'; version: 1; size: [number, number]; parts: unknown[]; name?: string; layer?: 'back' | 'front'; states?: string[]; palette?: Record<string, string>; loops?: Record<string, UISceneLoop>; images?: Record<string, string>; [more: string]: any }
  type UISceneSource = UIScene | HTMLElement | string | null;
  interface UIHearingOptions { from: string; late?: number; script?: string }
  interface UIHearing extends UILipsReader { readonly on: boolean; readonly why: string; readonly ready: Promise<boolean> | null; hear(clip: AudioBuffer | ArrayBuffer | Blob): Promise<[number, number][]>; destroy(): void }
  interface UIStageOptions { back?: UISceneSource; front?: UISceneSource; avatar?: UIRig | string | null; audio?: UIStageSound | null; lips?: UILipsReader | null; name?: string; still?: string; ring?: boolean; size?: number; /** 'full': the whole picture in a frame, not a face in a circle. Left out: as the character says. */ shape?: 'circle' | 'full'; /** How much is seen; comes before `shape`. */ view?: UIStageView; /** false: a mouse or a finger does not move its soft parts. */ touch?: boolean; /** An element that shows the words as they are said. */ captions?: HTMLElement | null; /** The eyes follow the pointer. */ watch?: boolean; seed?: number; /** A button on the character when the browser holds sound back: true, or your own words. */ unmute?: boolean | string; clock?: 'page' | 'manual' | UIStageClock; /** Drawings a second at most: one number, or one for each state, such as { idle: 8 }. */ fps?: number | Partial<Record<UIStageState, number>>; personality?: { energy?: number; curiosity?: number; sleepiness?: number; sleep?: boolean; /** Breath and small sway between glances and blinks: 1, or less; 0 is none, the cheapest rest. */ life?: number } }
  interface UILipsReader { open(node: AudioNode): void; read(seconds: number): string | number | Record<string, number> | null; close(): void }
  interface UILips extends UILipsReader { readonly on: boolean; readonly why: string; ready?: Promise<boolean> }
  interface UISpeech { words?: Array<{ text: string; start: number; end: number }>; visemes?: Array<[number, string | number]>; from?: number }
  /** What a followed wait's state (or 'failed') makes the character do; null leaves it as it is. */
  type UIStageFollow = Partial<Record<UIWaitState | 'failed', UIStageState | 'auto' | null | ((e: { state: UIWaitState; phase: UIWait['phase'] }) => UIStageState | 'auto' | null)>>;
  /** One time for several characters; it starts playing. `now` is the ms that have passed on it. */
  interface UIStageClock { readonly now: number; readonly playing: boolean; play(): UIStageClock; pause(): UIStageClock; step(ms: number): UIStageClock }
  interface UIStageVoice { add(chunk: string): UIStageVoice; end(): UIStageVoice; stop(): void }
  /** How much of a character is seen: by name, or a place in the units of its picture; '' is what its file says. */
  type UIStageView = 'face' | 'shoulders' | 'waist' | 'whole' | '' | { x?: number; y?: number; w: number; shape?: 'full' };
  interface UIStageTouch { at: [number, number]; to?: number[]; hard?: number; size?: number }
  interface UIStage {
    readonly el: HTMLElement; readonly canvas: HTMLCanvasElement; readonly ready: Promise<boolean>;
    /** Why there is no character, after `ready` gave false; else null. The event `error` carries the same. */
    readonly problem: { where: 'avatar' | 'drawing'; word: 'format' | 'version' | 'large' | 'address' | 'load' | 'canvas' | 'drawing'; error: Error } | null;
    state(state: UIStageState | 'auto' | (string & {})): string; mood(mood: string, amount?: number): string;
    level(v: number): UIStage; hear(v: number): UIStage; viseme(v: string | number | Record<string, number>): UIStage; say(speech: UISpeech, time?: () => number): boolean; stop(): UIStage;
    /** Talks a text without sound while it arrives in pieces. `pace` is words a second (2.5), `behind` how many ms may wait to be spoken (3000; Infinity speaks all). */
    read(options?: { pace?: number; behind?: number }): UIStageVoice;
    /** Says it in the voice of the device, or without sound where there is none; `done` tells which. */
    speak(text: string, options?: UISpeakOptions): { readonly done: Promise<string>; stop(): void };
    /** A face for a model's reply: thinks, talks, and reacts to what it says. */
    reply(options?: { pace?: number; behind?: number; sense?: (sentence: string) => string }): UIStageReply;
    react(name: UIReaction | (string & {})): boolean; watch(on?: boolean): UIStage;
    /** The character follows a waiting line until it ends; returns what lets it go. One at a time; null lets go. */
    follow(wait: Pick<UIWait, 'on' | 'state' | 'phase'> | null, map?: UIStageFollow): () => void;
    look(x: number | null, y?: number): UIStage; play(clip: string | object, options?: { mirror?: boolean }): boolean; poke(): UIStage; idle(name: string): UIStage;
    /** Sound was held back: shows the button, and a tap calls `retry` inside the tap. A retry that rejects or throws shows it again; false takes it away. */
    blocked(retry?: (() => unknown) | false): UIStage;
    /** Its soft parts, touched while it goes on. `place`: from a point of the window to a place of the package. The lists are the parts it landed on. */
    place(x: number, y: number): [number, number] | null; hit(blow: UIStageTouch): string[]; touch(name: 'poke' | 'pat' | 'slap' | 'squeeze', touch: UIStageTouch): string[];
    press(hand: { at: [number, number]; size?: number }): { readonly on: string[]; to(by: [number, number, number?]): void; free(): void };
    /** How far each soft part is from how it was drawn, where it has gone furthest, in pixels of the screen. */ readonly swings: { on: string; name: string; x: number; y: number }[];
    /** Shows more or less of the same character. */ view(view: UIStageView): Promise<boolean>; /** The names this one has. */ readonly views: string[];
    avatar(next: UIRig | string | null): Promise<boolean>; audio(source: UIStageSound | null): boolean; mic(source: UIStageSound | null): boolean; lips(reader: UILipsReader | null): UIStage;
    /** A ready scene by its name, a scene package, a picture address, or an element of your own such as a video. Null takes it away. */
    scene(where: 'back' | 'front', what: UISceneSource): Promise<boolean>;
    /** Draws one moment of a clip on a character at rest: for an editor or an export. */
    pose(clip: string | object, ms: number, seconds?: number): boolean;
    /** Records a clip as a video file that plays (mp4, else webm), in real time. `back` 'none' leaves the background out. */
    film(clip: string | object, options?: { fps?: number; size?: number; back?: string | null; signal?: AbortSignal }): Promise<{ blob: Blob; type: string; ext: 'mp4' | 'webm'; seconds: number }>;
    on(type: 'state' | 'clip' | 'mark' | 'word' | 'tap' | 'touch' | 'ready' | 'error' | 'blocked', fn: (detail: any) => void): () => void;
    supports(): { rig: boolean; lips: boolean; channels: string[]; clips: string[]; moods: string[]; reactions: string[]; states: string[]; canvas: boolean; film: boolean; motion: boolean };
    /** Moves it on and draws it. `calm`: nothing that is seen moves, so an app with its own clock may draw seldom until it is false. */
    step(ms: number): { readonly calm: boolean; [more: string]: unknown }; readonly now: { state: string; idle: string | null; mood: string; mouth: string; time: number; still: boolean; calm: boolean }; destroy(): void;
  }
  interface UIStageMaker {
    (host: HTMLElement, options?: UIStageOptions): UIStage;
    create(host: HTMLElement, options?: UIStageOptions): UIStage;
    clock(): UIStageClock;
    /** Wakes the graphics card for this page, once, at a moment nobody waits: while the app starts. `side`: the largest canvas to come, in dots. False where there is none. */ prepare(side?: number): Promise<boolean>;
    /** The names of the views this character has: 'face', 'shoulders', 'waist', 'whole'. */ views(rig: UIRig): string[];
    readonly contract: 1; /** How much a soft part moves, for `lively` of a file: 'calm', 'natural', 'lively'. */ readonly strengths: string[];
    /** `dataOnly`: every picture has to be inside the package. For one that came from a person. */
    check(rig: unknown, options?: { dataOnly?: boolean }): { rig: UIRig; notes: string[] };
    open(file: Blob): Promise<UIRig>;
    rigs: Record<string, UIRig>;
    scenes: Record<string, UIScene>;
    checkScene(scene: unknown, base?: string): object;
    readonly reactions: string[]; readonly ways: string[]; /** What a sentence calls for: `[pattern, reaction]`, the first that fits. Yours to change. */ senses: [RegExp, string][]; sense(sentence: string): string;
    readonly states: string[]; readonly follows: Record<string, string>; readonly moods: string[]; readonly visemes: string[]; readonly feel: Record<string, unknown>;
  }

  type UIMotionKind = 'tracks' | 'swap' | 'hide' | 'order' | 'mask' | 'marks';
  type UIMotionKey = [ms: number, value: number | string | boolean | null, ease?: 'linear' | 'snap' | 'hold'];
  interface UIMotionFile { format: 'forge-clip'; version: 1; name: string; needs: { channels: string[]; tags: string[] }; clip: Record<string, any> }
  interface UIMotionEdit {
    name: string; readonly clip: Record<string, any>; readonly rig: UIRig; readonly clips: string[]; readonly offer: { channels: string[]; tags: string[]; drawings(tag: string): string[] }; readonly can: { undo: boolean; redo: boolean };
    rows(): { kind: UIMotionKind; key: string; keys: UIMotionKey[] }[]; value(kind: UIMotionKind, key: string, ms: number): any;
    set(kind: UIMotionKind, key: string, ms: number, value: any, ease?: '' | 'linear' | 'snap' | 'hold'): number; move(kind: UIMotionKind, key: string, index: number, ms: number, value?: any): number; remove(kind: UIMotionKind, key: string, index?: number): UIMotionEdit;
    record(channel: string, points: [number, number][]): UIMotionEdit; about(more: { length?: number; layer?: string; priority?: number; interrupt?: boolean; trigger?: { state: string[] } }): UIMotionEdit; from(what: string | object): boolean;
    hold(on: boolean): UIMotionEdit; undo(): boolean; redo(): boolean; check(): { kind: UIMotionKind; key: string; text: string }[]; file(): UIMotionFile; save(): UIRig; on(fn: (edit: UIMotionEdit) => void): () => void;
  }
  interface UIMotion { el: HTMLElement; stage: UIStage; readonly edit: UIMotionEdit; open(file: Blob): Promise<boolean>; save(): UIRig | null; play(): void; pause(): void; show(ms: number): void; destroy(): void }
  interface UIMotionPart {
    (host: HTMLElement, options: { rig: UIRig; clip?: string; loop?: boolean; words?: Record<string, any>; /** Marks of these names sound in the preview; the file keeps only the name. */ sounds?: Record<string, string | (() => void)>; onSave?: (made: { rig: UIRig; file: UIMotionFile; problems: { kind: string; key: string; text: string }[] }) => unknown }): UIMotion;
    edit(rig: UIRig, name?: string): UIMotionEdit; apply(rig: UIRig, file: UIMotionFile): { rig: UIRig; notes: string[] }; thin(points: [number, number][], most?: number): [number, number][]; offer(rig: UIRig): UIMotionEdit['offer']; starters: Record<string, object>; words: Record<string, any>;
  }

  type UIPoint = [number, number];
  /** How a piece of a picture moves (docs/RIGS.md, "A face on a picture"). */
  type UIWay = 'sways' | 'twitches' | 'bounces' | 'wags' | 'feels' | 'waves' | 'hangs' | 'perks' | 'stays';
  interface UIFaceEye { from: UIPoint; to: UIPoint; up: UIPoint; down: UIPoint; iris?: UIPoint; brow?: UIPoint; lid?: string; lash?: string }
  /** Where the face is on a picture, in dots of it. */
  interface UIFace { head: { x: number; y: number; w: number; h: number; turn?: number }; neck?: UIPoint; eyes: UIFaceEye[]; mouth: { from: UIPoint; to: UIPoint; top: UIPoint; bottom: UIPoint; chin: UIPoint; nose?: number; open?: number; inside?: string; tongue?: string; teeth?: string } | null; bones?: { at: UIPoint; tip: UIPoint; wide?: number | [number, number]; soft?: number; piece?: [number, number, number, number]; from?: [number, number, number, number]; how: UIWay; name?: string }[]; pieces?: string; drawn?: boolean; keep?: string; keeps?: [number, number, number][] }
  interface UITaps { eyes: UIPoint[]; mouth: UIPoint | null }
  /** What the part finder found: the points of the features, in dots of the picture. */
  interface UIFound { score: number; seen: number; eyeL: Omit<UIFaceEye, 'brow'>; eyeR: Omit<UIFaceEye, 'brow'>; browL: UIPoint[]; browR: UIPoint[]; mouth: Record<'from' | 'to' | 'top' | 'bottom' | 'above' | 'below', UIPoint>; chin: UIPoint; top: UIPoint; nose: UIPoint; left: UIPoint; right: UIPoint }
  type UIPicture = HTMLImageElement | HTMLCanvasElement | ImageBitmap;
  /** What `find` adds: which eye cannot be seen, how sure each part is, how the head is held (degrees), and every face there is. */
  interface UIFaceHeld { score: number; seen: number; hidden: '' | 'left' | 'right'; sure: { eyes: number[]; mouth: number }; angle: { turn: number; nod: number | null; tilt: number | null }; all: { at: UIPoint; size: number; score: number; main: boolean }[] }
  /** A head straight from the side has only its points. */
  type UIFaceFound = (UIFound & UIFaceHeld & { side?: undefined }) | (UIFaceHeld & { side: 'left' | 'right'; eyes: [UIPoint]; mouth: UIPoint; nose: UIPoint });
  interface UIFinder { find?(picture: UIPicture, options?: { at?: UIPoint; signal?: AbortSignal }): Promise<UIFaceFound | null>; face(picture: UIPicture, hint?: UITaps): Promise<UIFound | null>; body?(picture: UIPicture, face: UIFound): Promise<{ elbow: UIPoint; hand: UIPoint }[]>; pet?(picture: UIPicture): Promise<{ eyes: [UIPoint, UIPoint]; mouth: UIPoint; nose: UIPoint; ears: [UIPoint, UIPoint]; agree: number } | null>; person?(picture: UIPicture): Promise<{ size: number; data: Float32Array }> }
  /** The maker's texts (docs/parts/maker.words.md). `{name}` places take the values. */
  interface UIMakerWords {
    drop?: string; dropMore?: string; choose?: string; camera?: string; other?: string; finding?: string; loading?: string; asking?: string;
    drawing?: string; stop?: string; tapHelp?: string; tapEye?: string; tapEye2?: string; tapMouth?: string; noEye?: string; oneEye?: string;
    noMouth?: string; nothing?: string; adjust?: string; again?: string; find?: string; ask?: string; eye?: string; eyeWide?: string;
    eyeHigh?: string; mouth?: string; mouthLeft?: string; mouthRight?: string; upper?: string; lower?: string; chin?: string; tryIt?: string;
    talk?: string; listen?: string; think?: string; happy?: string; worried?: string; laugh?: string; hello?: string; blinks?: string;
    talks?: string; teeth?: string; cutout?: string; cutting?: string; noCutout?: string; opens?: string; shows?: string; front?: string; describe?: string;
    describeHint?: string; make?: string; cost?: string; costPlan?: string; costNone?: string; goesTo?: string; goesWords?: string; go?: string;
    cancel?: string; provider?: string; more?: string; addPiece?: string; addTop?: string; addArms?: string; noArms?: string; addChest?: string; tapChest1?: string; tapChest2?: string; chest?: string; half?: string; halfSize?: string; noChest?: string; how?: string;
    remove?: string; tapShow?: string; tapRoot?: string; tapTip?: string; root?: string; tip?: string; extra?: string; extraSize?: string;
    goes?: string; sways?: string; twitches?: string; bounces?: string; wags?: string; feels?: string; waves?: string; stays?: string;
    wrong?: string; fix?: string; use?: string; useIn?: string; named?: string; unnamed?: string; unsaved?: string; unsavedIn?: string; unsavedFile?: string; unsavedAgain?: string; unsavedEarly?: string; filedOnly?: string; saving?: string; savedIn?: string; savedHere?: string; savedFile?: string; notSaved?: string; noAnswer?: string; startAgain?: string; startAgainMore?: string; naming?: string; nameHint?: string; hear?: string; hearStop?: string; hearLine?: string; allDone?: string; zoomFace?: string; zoomAll?: string; zoomIn?: string; zoomOut?: string; eyeTurn?: string; halfTop?: string; halfLow?: string; halfWide?: string; halfReset?: string; chestMeet?: string; chestMeets?: string; meet_line?: string; meet_left?: string; meet_right?: string; chestWears?: string; wear_follows?: string; wear_hangs?: string; wear_hard?: string; under?: string; underFree?: string; adjustIt?: string; tryHere?: string; tryHint?: string; preview?: string; shutIt?: string; atRest?: string; talking?: string; turning?: string; moving?: string; willShut?: string; staysShut?: string; bendIt?: string; keepShut?: string; bentTalk?: string; viewed?: string; view_face?: string; view_shoulders?: string; view_waist?: string; view_whole?: string; notOpen?: string; startOver?: string; startOverMore?: string; startedOver?: string; aside?: string; bringBack?: string; save?: string; fileName?: string; notPicture?: string; emptyPicture?: string; cantOpen?: string; cantRead?: string; elsewhere?: string;
    notRead?: string; noPicture?: string; failed?: string;
    describeMore?: string; withBody?: string; scene?: string; sceneHint?: string; smoothing?: string; smoothOffer?: string; smoothAgain?: string; smoothFailed?: string; smoothNone?: string; fetchNets?: string; fetching?: string; lookAgain?: string; helloStill?: string; toTalk?: string; connect?: string; drawnTalk?: string; letTalk?: string; special?: string; specialHint?: string; photoDrawn?: string; drawingLook?: string; isDrawing?: string; keepPhoto?: string; otherLook?: string; [style: `style_${string}`]: string | undefined; thenSmooth?: string; drawingFaces?: string; stopped?: string; someOff?: string; retryOff?: string; onlyNew?: string; noService?: string; takes?: string; takesSeconds?: string; takesMore?: string; many?: string;
    manyPlan?: string; manyNone?: string; retry?: string; goOn?: string; notFront?: string; service?: string; faces?: string; facesMore?: string; allFaces?: string;
    madeOf?: string; redraw?: string; drawIt?: string; useAnyway?: string; leaveOut?: string; useAgain?: string; ownPicture?: string; face_open?: string; face_wide?: string;
    face_round?: string; face_teeth?: string; face_small?: string; face_ajar?: string; face_soft?: string; face_half?: string; badStep?: string; badSmall?: string; face_laugh?: string; face_shut?: string; face_smile?: string; face_frown?: string; face_happy?: string; face_sad?: string; face_surprised?: string;
    face_angry?: string; face_left?: string; face_right?: string; face_scene?: string; is_empty?: string; is_waiting?: string; is_drawing?: string; is_checking?: string; is_ready?: string;
    is_used?: string; is_doubt?: string; is_out?: string; is_failed?: string; muchMore?: string; badHead?: string; badFace?: string; badMore?: string; badSame?: string; badOpen?: string; badRound?: string;
    badShut?: string; badTurn?: string; badSide?: string;
    [more: string]: string | undefined;
  }
  type UIMakerDrawn = Promise<string | Blob | { b64_json: string }>;
  interface UIPainterRequest { prompt: string; /** What the maker wants it for: `base`, `open`, … Services do not get it; an address of yours does. */ name?: string; aspect?: string; seed?: number; avoid?: string; signal?: AbortSignal }
  /** An image service (docs/parts/painter.md). Pictures are data: addresses; a mask is clear where the picture may change. */
  interface UIPainter {
    name: string; kind?: string; can: { create?: boolean; edit?: boolean; cut?: boolean; mask?: boolean; seed?: boolean; references?: boolean };
    /** Requests at once. */ parallel?: number; /** Dollars for one picture. */ price?: number; /** How long one picture takes. */ seconds?: number; /** A subscription pays. */ plan?: boolean; says?: 'instruction' | 'caption'; /** Pictures between two pictures. */ between?: UIPainterBetween;
    create?(request: UIPainterRequest): UIMakerDrawn; edit?(request: UIPainterRequest & { image: string; mask?: string; strength?: number; references?: string[] }): UIMakerDrawn;
    /** The same picture with its background taken away, clear there. */ cut?(request: { name: string; image: string; aspect?: string; signal?: AbortSignal }): UIMakerDrawn;
  }
  interface UIPainterOptions {
    kind: 'endpoint' | 'openai' | 'minimax' | 'workflow'; name?: string; price?: number; plan?: boolean; parallel?: number; says?: 'instruction' | 'caption'; can?: UIPainter['can']; fetch?: typeof fetch;
    key?: string; base?: string; model?: string; area?: '1K' | '2K' | '4K'; more?: object; /** `false`: this service has no masks. */ mask?: boolean;
    url?: string; headers?: Record<string, string> | (() => Record<string, string> | Promise<Record<string, string>>); /** Workflows with {{slots}}. */ create?: object | string; edit?: object | string; cut?: object | string; strength?: number; avoid?: string; wait?: number;
  }
  interface UIPainterBetween { nets(signal?: AbortSignal): Promise<string[]>; pair(request: { first: string; last: string; count: number; by: string; signal?: AbortSignal }): Promise<string[]> }
  interface UIPainterCard { kinds?: string[]; value?: Partial<UIPainterOptions>; more?: Partial<UIPainterOptions>; words?: Record<string, string>; /** `settings` has the key in it. */ onPainter?: (painter: UIPainter, settings: UIPainterOptions) => void }
  interface UIPainterFailure extends Error { kind: 'key' | 'money' | 'plan' | 'refused' | 'busy' | 'input' | 'service' | 'unreachable'; text: string }
  interface UIPainterPart { (options: UIPainterOptions): UIPainter; words: Record<string, string>; kinds: Record<string, (options: object) => object>; failure(kind: UIPainterFailure['kind'], text?: string): UIPainterFailure; toData(value: unknown): Promise<string>; card(host: HTMLElement, options?: UIPainterCard): { el: HTMLElement; use(): UIPainter | null; readonly settings: UIPainterOptions; destroy(): void } }
  type UIMakerFace = 'open' | 'wide' | 'round' | 'teeth' | 'small' | 'ajar' | 'soft' | 'half' | 'laugh' | 'smile' | 'frown' | 'shut' | 'happy' | 'sad' | 'surprised' | 'angry' | 'left' | 'right' | 'scene';
  /** One picture of the same head: what came, whether it is used, and why not. */
  interface UIMakerPiece { name: UIMakerFace; state: 'waiting' | 'drawing' | 'checking' | 'ready' | 'used' | 'doubt' | 'out' | 'failed'; why: string; picture: string; used: boolean; /** What was measured on it. */ numbers: Record<string, unknown> | null }
  type UIMakerStep = (done: number, count: number) => void;
  /** Draws the pictures between drawn faces. `get` fetches what is missing, after a press. */
  interface UIMakerBetween {
    state(signal: AbortSignal): Promise<{ ready: boolean; minutes?: number; text?: string; license?: string; command?: string; get?: (onStep: UIMakerStep, signal: AbortSignal) => Promise<void> }>;
    make(request: { rig: UIRig; all: object; onStep: UIMakerStep; signal: AbortSignal }): Promise<{ strips: object; images: Record<string, string>; notes?: string[] } | null>;
  }
  interface UIMakerOptions {
    picture?: string | Blob; name?: string; finder?: UIFinder | null; price?: number; plan?: boolean; provider?: string; size?: number; words?: UIMakerWords;
    /** When a connected service (`look`, or a painter that edits) is asked where the face is: offered beside the taps, or by itself before them. */
    point?: 'offer' | 'auto';
    /** Asks a vision model where the eyes and the mouth are. */
    look?: ((request: { picture: string; prompt: string; signal: AbortSignal }) => Promise<string | object>) | null;
    /** Draws the character of a picture again, from the front. */
    edit?: ((request: { pictures: string[]; prompt: string; aspect: string; area: string; signal: AbortSignal }) => UIMakerDrawn) | null;
    /** Draws a new character from words. */
    create?: ((request: { prompt: string; aspect: string; area: string; signal: AbortSignal }) => UIMakerDrawn) | null;
    /** The image service that draws a character and its faces; `edit` and `create` are the short form of it. */
    painter?: UIPainter | null;
    /** A painter of its own for what lies under a chest, with its own `name`, `price`, `plan` and `seconds`; without it `painter` does that too. */
    under?: UIPainter | null;
    /** What the picture shows, in a few words, for a service that works from captions. */ description?: string;
    /** `true`, or the options of the card: the person may name a service of their own (needs the part painter). */
    settings?: boolean | UIPainterCard | null;
    /** What draws the pictures between the faces (docs/parts/maker.smooth.md). A workflow server does it by itself. */ between?: UIMakerBetween | null;
    /** Your way to the app's settings; may answer with a painter. */ connect?: () => void | UIPainter | Promise<void | UIPainter>;
    /** `true`: without drawn mouths the mouth is bent, as before; else it stays shut (`"speaks": "still"` in its face). */ bends?: boolean;
    /** Looks a person in a photo can be drawn in first (docs/parts/maker.drawn.md); false: none are offered. */ styles?: string[] | false;
    /** The picture is a drawing in this look. */ style?: string;
    /** What belongs to this head and has to be in every picture. */ keep?: string | { always?: string; open?: string; lids?: string } | null;
    /** How long one picture takes, when the painter does not say. */ seconds?: number;
    /** How the app shows a character, for the preview: the options it gives its stage. */ frame?: UIStageOptions;
    /** The name of the app, for "Save to …". */ app?: string;
    /** A voice of your own, for the button "Hear it speak": the sound of a line, as for the part talk. Without it the device's voice is used; with neither there is no button. */ voice?: UITalkOptions['voice'];
    /** Save was pressed. A promise: the bar shows saving and, when it is rejected, the message. `false`: not saved, and the app said why. */
    onAccept?: (made: { rig: UIRig; face: UIFace; /** For the option `shape` of the stage. */ shape: 'circle' | 'full' }) => unknown; onChange?: (made: { rig: UIRig }) => void;
    /** All faces that were asked for have come back. The place for a name, a voice and a personality. */
    onBuilt?: (built: { rig: UIRig; description: string; pieces: UIMakerPiece[] }) => void;
  }
  interface UIMaker {
    /** There is a character that was not saved as it is now. */ readonly unsaved: boolean; /** What the Save button does; true when it is kept. */ save(): Promise<boolean>;
    /** A new character from words, then its faces. True when the first picture has a face. */
    invent(who: string, how?: { keys?: UIMakerFace[]; body?: boolean; scene?: string }): Promise<boolean>;
    /** Faces for the picture that is there; without names the six that matter most. Done when all are back. */
    build(names?: UIMakerFace[]): Promise<boolean>;
    /** Takes a saved character back in with all it has (docs/parts/maker.adjust.md); false when it was not made from a picture. */ open(rig: UIRig | Blob | string): Promise<boolean>;
    /** How much is seen. */ look(view: 'face' | 'shoulders' | 'waist' | 'whole'): Promise<boolean>; /** What a view shows, in the units of the picture; without `at` the one that is worked out. */ frame(view: 'face' | 'shoulders' | 'waist' | 'whole', at?: { x: number; y: number; w: number } | null): Promise<boolean>; /** Opens the preview. */ preview(): void;
    readonly pieces: { readonly pieces: UIMakerPiece[]; readonly busy: boolean; own(name: UIMakerFace, picture: string | Blob): Promise<boolean>; use(name: UIMakerFace, yes?: boolean): boolean; halt(): void };
    painter: UIPainter | null;
    el: HTMLElement; picture(source: string | Blob): Promise<boolean>; find(): Promise<boolean>; mark(points: Partial<UITaps>): Promise<void>; ask(): Promise<boolean>; draw(words?: string): Promise<boolean>; readonly extras: { list: object[]; clear(): void }; /** The points of the face; may be set. */ face: UIFace | null; /** Where the picture lies in the one that was brought: left, top, dots of that one for each dot. */ readonly from: [number, number, number] | null; readonly made: { rig: UIRig } | null; readonly stage: UIStage | null; readonly busy: boolean; ready: Promise<boolean>; destroy(): void }
  interface UIMakerPart { (host: HTMLElement, options?: UIMakerOptions): UIMaker; words: Record<string, string> }
  interface UITalkLine { who: string; text: string; words: { text: string; start: number; end: number }[]; length: number }
  type UITalkSound = Blob | string | AudioBuffer | null;
  interface UITalkFilm { size?: [number, number]; fps?: number; captions?: boolean }
  interface UITalkVideo { blob: Blob; type: string; ext: 'mp4' | 'webm'; seconds: number; /** False when only the device's voice spoke, which no browser records. */ sound: boolean }
  interface UITalkOptions {
    characters: Record<string, UIRig | string>; script?: string; /** Who of the script is played by whom. */ cast?: Record<string, string>; edit?: boolean; film?: UITalkFilm;
    /** A voice of your own: the sound of a line. */
    voice?: ((line: { name: string; text: string; signal: AbortSignal }) => Promise<UITalkSound | { audio: UITalkSound; words?: { text: string; start: number; end: number }[] }>) | null;
    voices?: Record<string, UISpeakOptions>; sense?: (sentence: string) => string; words?: Record<string, string>;
  }
  interface UITalk { el: HTMLElement; play(): Promise<void>; pause(): void; script(next: string): void; record(more?: UITalkFilm): Promise<UITalkVideo | null>; readonly lines: UITalkLine[]; readonly playing: boolean; stages(): Record<string, UIStage>; on(type: 'play' | 'line' | 'pause' | 'end' | 'film', fn: (detail: any) => void): () => void; destroy(): void }
  /** The verbs of UIComponents.markdown, for a face. */
  interface UIStageReply { push(piece: string): UIStageReply; think(): UIStageReply; tool(step?: { state?: string }): UIStageReply; done(): UIStageReply; stop(): void; fail(): void }
  interface UISpeakOptions { voice?: SpeechSynthesisVoice; lang?: string; rate?: number; pitch?: number; volume?: number }
  type UIReaction = 'agree' | 'disagree' | 'laugh' | 'surprise' | 'celebrate' | 'wink' | 'greet' | 'sympathy';

  type UIWaitState = 'working' | 'thinking' | 'drafting' | 'searching' | 'reading' | 'loading' | 'model' | 'queued' | 'picture' | 'tool' | 'connecting' | 'saving' | 'listening' | 'speaking';
  interface UIWaitOptions {
    state?: UIWaitState; label?: string; detail?: string; value?: number | null; position?: number; since?: number | string | Date; usual?: number; after?: number; long?: number; stall?: number;
    size?: 'row' | 'inline' | 'block'; ratio?: string | number; cancel?: boolean; onCancel?: () => void; onRetry?: () => void;
  }
  /** A waiting line of its own in a chat message; state 'done' ends it. */
  type UIChatLine = Omit<UIWaitOptions, 'state'> & { id: string | number; state?: UIWaitState | 'done' };
  interface UIWait {
    /** Told of each change of state or phase; returns what stops it. */
    on(type: 'state', fn: (e: { state: UIWaitState; phase: UIWait['phase'] }) => void): () => void;
    /** Told once, when the wait is over. */
    on(type: 'end', fn: () => void): () => void;
    el: HTMLElement; readonly state: UIWaitState; readonly waited: number; readonly phase: 'quiet' | 'short' | 'long' | 'stalled' | 'failed';
    set(changes: Pick<UIWaitOptions, 'state' | 'label' | 'detail' | 'value' | 'position' | 'usual'>): UIWait; beat(): UIWait; level(level: number): UIWait; fail(message?: string): UIWait;
    done(content?: Node | string | (Node | string)[]): unknown; destroy(): void;
  }
  interface UITextPiece { kind: 'text' | 'thinking' | 'tool'; text: string; closed: boolean; name?: string; result?: boolean }
  interface UIThinkingMarker { kind: 'thinking' | 'tool' | 'answer' | 'drop'; tag?: string; open?: string; close?: string; end?: string; answer?: string; pattern?: boolean; first?: boolean; claims?: boolean; wrapper?: boolean; result?: boolean; strike?: boolean }
  interface UIThinkingStats { seconds?: number; tokens?: number; words?: number }
  interface UIMarkdownRule {
    name?: string; on?: boolean; open?: string | string[]; close?: string | string[]; pattern?: string; flags?: string; tag?: 'em' | 'strong' | 'code' | 'del' | 'a'; mark?: '*' | '_';
    block?: boolean; across?: boolean; loose?: boolean; solid?: boolean; edges?: 'any' | 'begin'; inside?: string; outside?: string; phrase?: boolean; match?: string;
    style?: string; color?: string; class?: string; hide?: boolean; alone?: boolean; voice?: boolean; label?: string; curly?: boolean;
  }
  interface UIMarkdownMode { name?: string; extends?: string | null; rules?: UIMarkdownRule[]; breaks?: boolean; sloppy?: boolean; look?: string }
  interface UIMarkdownProblem { rule?: unknown; name?: string; message: string }
  interface UIMarkdownOptions {
    mode?: string | UIMarkdownMode | UIMarkdownRule[]; thinking?: 'closed' | 'open' | 'hidden' | 'text'; markers?: UIThinkingMarker[]; images?: boolean | ((url: string) => boolean); link?: (url: string) => string | false | void; media?: (url: string) => string;
    voices?: Record<string, string>; breaks?: boolean; html?: false; highlight?: false | ((code: HTMLElement, language: string) => void); maths?: false | ((tex: string, block: boolean) => Node | string | null); embeds?: { pattern: RegExp; render: (match: RegExpMatchArray) => Node | string | null }[];
    fences?: Record<string, (text: string) => HTMLElement | null>; fold?: number; album?: string; onQuote?: (markdown: string) => void; onProblem?: (problem: UIMarkdownProblem) => void;
  }
  interface UIMarkdown {
    readonly el: HTMLElement; readonly text: string; readonly open: boolean; readonly mode: string; readonly problems: UIMarkdownProblem[];
    set(text: string, open?: boolean, extra?: { thinking?: string; stats?: UIThinkingStats | UIThinkingStats[]; ended?: 'done' | 'stopped' | 'failed' }): HTMLElement;
    push(piece: string): UIMarkdown; think(piece: string): UIMarkdown; tool(call: { id?: string | number; name?: string; text?: string; state?: 'running' | 'done' | 'failed'; result?: boolean }): UIMarkdown;
    done(stats?: UIThinkingStats | UIThinkingStats[]): UIMarkdown; stop(): UIMarkdown; fail(): UIMarkdown; options(change: UIMarkdownOptions): UIMarkdown; redraw(): UIMarkdown;
    readonly answer: string; plain(): string; rich(): string; copy(as?: 'markdown' | 'plain'): Promise<boolean>; source(on?: boolean): UIMarkdown; quote(): string; find(words: string): number; destroy(): void;
  }
  interface UIMarkdownPart {
    (element: HTMLElement, options?: UIMarkdownOptions): UIMarkdown;
    html(text: string, options?: UIMarkdownOptions & { stats?: UIThinkingStats | UIThinkingStats[] }): string; check(mode: UIMarkdownOptions['mode']): UIMarkdownProblem[]; ready(): boolean; readonly modes: Record<string, UIMarkdownMode>; readonly styles: string[];
  }
  interface UIFollow { readonly following: boolean; toEnd(smooth?: boolean): void; grew(count?: number): void; destroy(): void }
  interface UIChatStep { id: string | number; label?: string; detail?: unknown; state?: 'running' | 'done' | 'failed' | 'denied' | 'ask' }
  interface UIChatMeta { time?: string; model?: string; note?: string; tokens?: number; seconds?: number; context?: [used: number, total: number] }
  interface UIChatVersion { text: string; thought?: string; thoughtFor?: number; steps?: UIChatStep[]; sources?: { title?: string; url: string }[]; meta?: UIChatMeta }
  interface UIChatMessage {
    /** The waiting line without an id, else the newest with one, or null. */
    readonly waiting: UIWait | null;
    readonly id: string; readonly role: 'user' | 'assistant'; readonly el: HTMLElement; text: string; readonly versions: string[]; readonly open: boolean;
    wait(state?: UIWaitState | UIWaitOptions | UIChatLine): UIChatMessage; append(piece: string): UIChatMessage; think(piece: string): UIChatMessage; step(step: UIChatStep): UIChatMessage;
    sources(list: { title?: string; url: string }[]): UIChatMessage; done(meta?: UIChatMeta): UIChatMessage; fail(message?: string, retry?: (message: UIChatMessage) => void): UIChatMessage;
    again(): UIChatMessage; version(): number; version(n: number): UIChatMessage; edit(): void; remove(): void;
  }
  interface UIChatNote { readonly id: string; readonly role: 'note'; readonly el: HTMLElement; text: string; remove(): void }
  interface UIChatOptions {
    label?: string; markdown?: boolean | ((element: HTMLElement, text: string, open: boolean) => void); highlight?: (code: HTMLElement, language: string) => void; images?: boolean; breaks?: boolean; /** Options for the part markdown, when it is loaded. */ text?: UIMarkdownOptions;
    onRegenerate?: (reply: UIChatMessage) => void; onEdit?: (question: UIChatMessage, text: string) => boolean | void; onAllow?: (reply: UIChatMessage, step: string, yes: boolean) => void;
    onVersion?: (reply: UIChatMessage, n: number) => void; onBusy?: (busy: boolean, reply: UIChatMessage) => void; onFollow?: (following: boolean) => void;
  }
  interface UIChat {
    el: HTMLElement; end: UIFollow; readonly messages: (UIChatMessage | UIChatNote)[]; get(id: string | number): UIChatMessage | UIChatNote | null;
    add(message: { id?: string | number; role: 'note'; text?: string }): UIChatNote;
    add(message?: { id?: string | number; role?: 'user' | 'assistant'; text?: string; thought?: string; versions?: (string | UIChatVersion)[]; meta?: UIChatMeta }): UIChatMessage;
    cut(message: UIChatMessage): void; clear(): void; destroy(): void;
  }
  interface UIMenuItem {
    label: string; icon?: UIIconName | Element; /** A node of your own before the words, and one after them. */ lead?: Node; tail?: Node; id?: string; className?: string;
    /** One of a choice: the radio items that stand together are a group. */ radio?: boolean; hint?: string; badge?: string | number; keys?: string; href?: string; download?: boolean | string; title?: string; data?: Record<string, string | number>; danger?: boolean; disabled?: boolean;
    /** With stay the menu stays open, and run gets the new state of checked. */
    checked?: boolean; stay?: boolean; items?: UIMenuList; run?: (value: any) => void;
  }
  interface UIDropTarget { id: string; label: string; detail?: string; icon?: UIIconName; accept?: string }
  /** What is known of files before they are dropped. event: the drag, paste or change event; none for take(). */
  interface UIDropDrag { types: string[]; count: number; event?: Event }
  type UIMenuList = (UIMenuItem | '-' | { heading: string })[];
  interface UIPickItem { id?: unknown; label: string; hint?: string; icon?: UIIconName; group?: string; keys?: string; words?: string; disabled?: boolean; picture?: () => Node; [more: string]: any }
  interface UICommand {
    id: string; label?: string | (() => string); run: () => void; keys?: string | string[]; group?: string | (() => string); icon?: UIIconName; hint?: string | (() => string); words?: string | (() => string);
    when?: () => boolean; hidden?: boolean; typing?: boolean; over?: boolean; repeat?: boolean;
  }
  interface UIUnlock { ok: boolean; message?: string; retryAfter?: number; [more: string]: any }
  interface UIPickerItem {
    id: string | number; name: string; image?: string; emoji?: string; badge?: string | number; group?: string; note?: string; disabled?: boolean;
    status?: 'live' | 'idle' | 'success' | 'warning' | 'danger' | 'info'; statusText?: string; /** Said in place of the name and state. */ ariaLabel?: string; style?: Record<string, string>; className?: string; data?: any; fixed?: boolean; [more: string]: any;
  }
  interface UIAttachment { id: number; there?: boolean; file: File; state: 'waiting' | 'sending' | 'done' | 'failed'; result?: any }
  interface UIJob { label?: string; value?: number | null; detail?: string; state?: 'running' | 'paused' | 'done' | 'failed' | 'cancelled' | 'unknown' }
  interface UIJobAction { id: string; label: string; icon?: UIIconName; danger?: boolean }

  interface UIMaths { readonly node: HTMLElement; readonly state: 'waiting' | 'done' | 'broken'; readonly ready: Promise<void>; tex: string; destroy(): void }
  interface UIReactionItem { emoji: string; count?: number; mine?: boolean; who?: string[] }
  interface UIReactionsOptions {
    items?: UIReactionItem[]; quick?: string[]; all?: false | { emoji: string; name: string; words?: string; group?: string }[]; add?: boolean; readOnly?: boolean; onChange?: (emoji: string, on: boolean, items: UIReactionItem[]) => unknown;
  }
  interface UIReactions { readonly node: HTMLElement; items: UIReactionItem[]; toggle(emoji: string): void; open(at?: Element): void; destroy(): void }
  type UIApprovalScope = string | { id: string; label?: string; hint?: string };
  interface UIApprovalRequest {
    id: string; tool?: string; title?: string; titleDone?: string; agent?: string | { name: string; image?: string }; why?: string; target?: string; targetIcon?: UIIconName; command?: string; args?: any; diff?: string | UIDiffOptions;
    danger?: boolean; icon?: UIIconName; note?: string; scopes?: UIApprovalScope[]; answer?: boolean; expires?: number | string | Date; state?: 'waiting' | 'allowed' | 'denied' | 'expired'; scope?: string; by?: string; reason?: string; time?: number | string;
  }
  interface UIApprovalsOptions {
    items?: UIApprovalRequest[]; scopes?: UIApprovalScope[]; all?: boolean; label?: string; onExpire?: (request: UIApprovalRequest) => void;
    onAnswer?: (request: UIApprovalRequest, answer: { allow: boolean; scope?: string; reason?: string }) => unknown;
  }
  interface UIApprovals {
    readonly node: HTMLElement; items: UIApprovalRequest[]; readonly waiting: number; add(request: UIApprovalRequest): void; update(id: string, change: Partial<UIApprovalRequest>): void; remove(id: string): void; focus(id?: string): void; destroy(): void;
  }
  interface UIDiffOptions {
    before?: string; after?: string; patch?: string; title?: string; from?: string; to?: string; view?: 'one' | 'side'; context?: number; wrap?: boolean; words?: boolean;
    language?: string; highlight?: boolean; height?: number | string; tools?: boolean; name?: string; label?: string;
  }
  interface UIDiff {
    readonly node: HTMLElement; readonly added: number; readonly removed: number; readonly files: { from: string; to: string; added: number; removed: number }[]; view: 'one' | 'side'; wrap: boolean;
    set(next: UIDiffOptions): void; next(): void; previous(): void; openAll(): void; patch(): string; destroy(): void;
  }
  interface UIComposerQuote { markdown: string; name?: string; id?: string }
  interface UIComposerMessage { text: string; markdown: string; quotes: UIComposerQuote[]; files: { file: File; result?: any }[]; mentions: { id?: string; label: string; sign: string }[]; chat: string }
  interface UIComposerOption { id?: string; label: string; hint?: string; icon?: UIIconName; picture?: () => Node; words?: string; group?: string; disabled?: boolean; insert?: string; run?: (composer: UIComposer) => void }
  type UIComposerMenu = UIComposerOption[] | ((query: string) => UIComposerOption[] | Promise<UIComposerOption[]>);
  interface UIComposerDraft { text: string; at?: number; quotes?: UIComposerQuote[] }
  interface UIComposerDrafts { get(chat: string): UIComposerDraft | string | null | undefined | void | Promise<UIComposerDraft | string | null | undefined | void>; set(chat: string, draft: UIComposerDraft): unknown; clear(chat: string): unknown }
  interface UIComposerOptions {
    label?: string; placeholder?: string; chat?: string; enter?: 'auto' | 'send' | 'line' | boolean; modEnter?: 'send' | 'line'; queue?: boolean; layout?: 'stack' | 'line' | 'grow';
    /** What a button says under the pointer. */ titles?: { attach?: string; send?: string; stop?: string }; /** False: it cannot go now. */ canSend?: (message: { text: string; files: UIAttachment[] }) => boolean;
    /** Enter while an answer comes, without `queue`. */ onBusy?: () => void; /** Arrow up in an empty field; false leaves the key alone. */ onUp?: () => unknown;
    /** A paste that makes the text longer than this is offered as a file. */ longText?: number | (() => number); longTextName?: string; onLongText?: (paste: { text: string; attach(): void }) => void;
    /** Elements the page has already; they keep their id and what listens to them. */
    use?: { field?: HTMLTextAreaElement; attach?: HTMLButtonElement; send?: HTMLButtonElement; stop?: HTMLButtonElement };
    files?: boolean | { accept?: string; maxSize?: number | ((file: File) => number); pasteAccept?: string; maxFiles?: number; page?: boolean; multiple?: boolean; /** Where files are dropped, when not on the box. */ zone?: HTMLElement; onRefused?: (list: { file: File; why: 'type' | 'size' | 'count' | 'target' }[]) => void; send?: (file: File, on: { progress: (n: number) => void; signal: AbortSignal }) => Promise<any>; thumbs?: boolean | 'films' | (() => boolean | 'films'); failed?: string | ((error: any, file: File) => string | false); retry?: string; /** An element of your own for a file, made anew when it changes. */ chip?: (item: UIAttachment, on: { remove(): void; again(): void }) => HTMLElement; /** Somebody took it away. */ onRemove?: (item: UIAttachment) => void; onChange?: (items: UIAttachment[], chat: string) => void; /** A dialog of the app's own. */ choose?: () => void; paste?: boolean | Element | null };
    start?: Node | (Node | null | false)[]; end?: Node | (Node | null | false)[]; voice?: Node; above?: Node | Node[]; below?: Node | Node[]; drafts?: false | UIComposerDrafts; menus?: Record<string, UIComposerMenu | { items: UIComposerMenu; first?: boolean; label?: string | (() => string) }>;
    onSend?: (message: UIComposerMessage) => unknown; onStop?: () => void; onInput?: (text: string) => void;
  }
  interface UIComposer {
    readonly node: HTMLFormElement; readonly field: HTMLTextAreaElement; readonly slots: { above: HTMLElement; start: HTMLElement; end: HTMLElement; voice: HTMLElement; below: HTMLElement }; readonly buttons: { attach: HTMLButtonElement | null; send: HTMLButtonElement; stop: HTMLButtonElement };
    text: string; readonly quotes: UIComposerQuote[]; quote(from: string | { text?: string; markdown?: string; name?: string; id?: string }): void; readonly files: any; choose(): void;
    insert(text: string, options?: { focus?: boolean }): void; send(): boolean; focus(): void; busy: boolean; stopping: boolean; placeholder: string | null; disabled: boolean; enter: 'auto' | 'send' | 'line' | boolean; chat: string; clear(): void;
    /** Files by the rules of `files`. */ take(files: Iterable<File>): void; /** Asks `thumbs` again. */ refresh(): void; /** Somebody else is here now: everything leaves the page, nothing is written. */ reset(): void; destroy(): void;
  }
  type UIVoiceText = string | null | undefined | AsyncIterable<string>;
  interface UIVoiceFacts { signal: AbortSignal; language: string; seconds?: number; /** For one that is live: ms of quiet so far, 0 while somebody speaks. */ still?: (ms?: number) => void }
  /** Gets the finished recording. */
  type UIVoiceRecogniser = (file: File, facts: UIVoiceFacts) => UIVoiceText | Promise<UIVoiceText>;
  /** Gets the pieces of 16 kHz sound as they come. */
  type UIVoiceLive = ((sound: AsyncIterable<Int16Array>, facts: UIVoiceFacts) => UIVoiceText | Promise<UIVoiceText>) & { live: true };
  type UIVoiceState = 'idle' | 'asking' | 'listening' | 'working' | 'failed';
  type UIVoiceWhy = '' | 'refused' | 'missing' | 'insecure' | 'broken' | 'failed' | 'empty';
  interface UIVoiceQuiet { playing?: boolean; paused?: boolean; pause(): unknown; play(): unknown }
  interface UIVoiceOptions<R = UIVoiceRecogniser | UIVoiceLive> {
    transcribe: R; pause?: number | false; format?: 'wav' | 'browser'; language?: string | (() => string); hush?: UIVoiceQuiet | UIVoiceQuiet[];
    /** For a text field in a box of your own. */
    place?: { button: HTMLElement; above: HTMLElement }; chat?: () => unknown; elsewhere?: (text: string, chat: any) => void;
    failed?: string | ((error: any) => string); onText?: (text: string, recording: File | null) => void; onState?: (state: UIVoiceState, why: UIVoiceWhy, error: any) => void;
  }
  interface UIVoice {
    readonly button: HTMLButtonElement; readonly strip: HTMLElement; readonly state: UIVoiceState; readonly error: UIVoiceWhy; readonly stream: MediaStream | null; readonly recording: File | null;
    start(): void; stop(): Promise<void>; cancel(): void; retry(): void; microphones(): Promise<{ id: string; label: string }[]>; microphone: string; disabled: boolean; destroy(): void;
  }
  interface UIVoiceMaker {
    (to: UIComposer | HTMLElement, options: UIVoiceOptions<UIVoiceRecogniser>): UIVoice; (to: UIComposer | HTMLElement, options: UIVoiceOptions): UIVoice; of(to: UIComposer | HTMLElement): UIVoice | null;
    post(address: string, options?: { field?: string; fields?: Record<string, string | null>; headers?: HeadersInit | (() => HeadersInit | Promise<HeadersInit>); method?: string; credentials?: RequestCredentials; read?: (response: Response) => UIVoiceText | Promise<UIVoiceText> }): UIVoiceRecogniser;
    browser(options?: { local?: boolean }): UIVoiceLive | null;
  }
  interface UILanesCard {
    id: string; title: string; text?: string; image?: string; labels?: (string | { text: string; colour?: number; kind?: 'accent' | 'success' | 'warning' | 'danger' | 'info' })[];
    meta?: (string | { text: string; icon?: UIIconName; label?: string; kind?: 'success' | 'warning' | 'danger' | 'info' })[]; people?: (string | { name: string; image?: string })[]; data?: any;
  }
  interface UILane { id: string; title: string; colour?: number; folded?: boolean; cards: UILanesCard[]; data?: any }
  interface UILanesChange { kind: 'move' | 'add' | 'edit' | 'remove' | 'fold' | 'undo' | 'redo'; id?: string; card?: UILanesCard; from?: string; to?: string; oldIndex?: number; index?: number; folded?: boolean }
  interface UILanesOptions {
    lanes?: (Omit<UILane, 'cards'> & { cards?: Partial<UILanesCard>[] })[]; label?: string; name?: string; add?: boolean | ((lane: string) => void); readOnly?: boolean; narrow?: number;
    card?: (card: UILanesCard) => Node | null | undefined; menu?: (card: UILanesCard) => UIMenuList; laneMenu?: (lane: UILane) => UIMenuList;
    onOpen?: (card: UILanesCard, lane: string) => void; onChange?: (lanes: UILane[], change: UILanesChange) => void;
  }
  interface UILanes {
    readonly node: HTMLElement; lanes: UILane[]; card(id: string): UILanesCard | null; add(lane: string, card: Partial<UILanesCard>, index?: number): string;
    update(id: string, change: Partial<UILanesCard>): boolean; remove(id: string): boolean; move(id: string, lane?: string, index?: number): boolean;
    write(lane: string): void; rename(id: string): void; fold(lane: string, on?: boolean): void; show(lane: string): void; focus(id: string): void;
    undo(): boolean; redo(): boolean; readonly canUndo: boolean; readonly canRedo: boolean; destroy(): void;
  }
  interface UIBoardItem { id: string; type: string; x: number; y: number; w: number; h: number; title?: string; data?: any; locked?: boolean }
  interface UIBoardType { label: string; icon?: UIIconName; width?: number; height?: number; minWidth?: number; minHeight?: number; data?: unknown | (() => unknown); render: (item: UIBoardItem, body: HTMLElement) => Node | void }
  interface UIBoardOptions {
    types: Record<string, UIBoardType>; items?: Partial<UIBoardItem>[]; grid?: number; snap?: boolean; palette?: boolean; width?: number; height?: number; label?: string;
    narrow?: number; minWidth?: number; minHeight?: number; readOnly?: boolean; menu?: (items: UIBoardItem[]) => UIMenuList;
    onChange?: (items: UIBoardItem[], change: { kind: string }) => void; onSelect?: (ids: string[]) => void; onOpen?: (item: UIBoardItem) => void;
  }
  interface UIBoard {
    items: UIBoardItem[]; readonly selected: string[]; select(ids: string | string[] | null): void; add(type: string, more?: Partial<UIBoardItem>): string;
    remove(): unknown; duplicate(): unknown; front(): unknown; back(): unknown; lock(): unknown; update(id: string, change: Partial<UIBoardItem>): unknown; undo(): unknown; redo(): unknown; destroy(): void;
  }

  interface UIFrame { key?: string | null; polygon: UIPoint[]; over?: UIPoint[][]; bbox?: [number, number, number, number]; reading_idx?: number; check?: string | null; [more: string]: any }
  type UIFrameFeature = 'snapFrames' | 'snapEdges' | 'snapGaps' | 'gaps' | 'sketch' | 'glass' | 'sizes' | 'tips';
  interface UIFramesOptions {
    /** Which way the panels are read; a cut frame keeps its id on the piece that is read first. */
    reading?: 'ltr' | 'rtl';
    image?: string; size?: UIPoint; alt?: string; frames?: Partial<UIFrame>[]; min?: number; corners?: number; snap?: number; clickCorner?: boolean; gap?: number; gutter?: number; tools?: string[] | null;
    features?: Partial<Record<UIFrameFeature, boolean>>; hide?: UIFrameFeature[]; remember?: string; suggestions?: ([number, number, number, number] | UIPoint[])[];
    find?: (point: UIPoint) => UIPoint[] | null | Promise<UIPoint[] | null>;
    onChange?: (frames: UIFrame[], change: { kind: string }) => void; onSelect?: (places: number[]) => void; onStatus?: (text: string) => void; onBusy?: (on: boolean) => void;
    onReady?: (editor: UIFrames) => void; onFeatures?: (on: Record<UIFrameFeature, boolean>) => void;
  }
  interface UIFrames {
    readonly node: HTMLElement; value(): UIFrame[]; load(frames: Partial<UIFrame>[]): void; readonly size: UIPoint | null; readonly busy: boolean; readonly tool: string | null; readonly zoom: number;
    reading: 'ltr' | 'rtl';
    readonly selected: number[]; select(places: number | number[] | null): void; setTool(name: 'draw' | 'lasso' | 'cut' | 'find' | null): void;
    add(polygon: UIPoint[], data?: Record<string, unknown>): number | null; square(): number | null; remove(): boolean; merge(): boolean; even(width?: number): boolean; straighten(): boolean; duplicate(): boolean;
    readonly features: Record<UIFrameFeature, boolean>; setFeature(name: UIFrameFeature, on: boolean): void; split(from: UIPoint, to: UIPoint): boolean; halve(way?: 'across' | 'down'): boolean;
    move(from: number, to: number): boolean; data(index: number, more: Record<string, unknown>): boolean; order(way?: 'ltr' | 'rtl' | 'vertical'): boolean; suggest(boxes: UIFramesOptions['suggestions']): void;
    undo(): boolean; redo(): boolean; zoomTo(zoom: number, around?: { clientX: number; clientY: number }): void; key(event: KeyboardEvent): boolean;
    crop(place: number, type?: string, quality?: number): Promise<Blob>; destroy(): void;
  }

  /** A region: `mask` is a grey picture, white where the region is (a data: address, another address or a Blob; out: a data: address, a Blob when asked, null when empty). `colour` is 1 to 8, a chart colour of the theme. */
  interface UIRegion { key?: string; name?: string; colour?: number; mask?: string | Blob | null; [more: string]: any }
  /** A handle, in pixels of the picture: a point has `at`, a line `from` and `to`. */
  interface UIRegionHandle { key?: string; name?: string; kind?: 'point' | 'line'; at?: UIPoint; from?: UIPoint; to?: UIPoint; [more: string]: any }
  type UIRegionTool = 'brush' | 'eraser' | 'move';
  interface UIRegionsOptions {
    image?: string; size?: UIPoint; alt?: string; regions?: UIRegion[]; handles?: UIRegionHandle[]; region?: number; tool?: UIRegionTool;
    /** The brush across in pixels of the screen (2 to 300), its soft edge (0 to 1), the longer side of a region's picture in dots (64 to 2048). */
    brush?: number; soft?: number; mask?: number;
    onChange?: (change: { kind: 'paint' | 'erase' | 'handle' | 'undo' | 'redo'; region?: number; handle?: number }) => void; onReady?: (editor: UIRegions) => void;
  }
  interface UIRegions {
    readonly node: HTMLElement; ready: Promise<UIRegions>; readonly size: UIPoint | null; readonly maskSize: UIPoint | null; readonly handles: UIRegionHandle[];
    value(ask?: { as?: 'blob' }): Promise<{ size: UIPoint; regions: UIRegion[]; handles: UIRegionHandle[] }>; mask(place: number, ask?: { as?: 'blob' }): Promise<string | Blob | null>;
    load(what: { regions?: UIRegion[]; handles?: UIRegionHandle[] }): Promise<UIRegions>;
    tool: UIRegionTool; region: number; brush: number; soft: number; readonly zoom: number; zoomTo(zoom: number): void;
    readonly canUndo: boolean; readonly canRedo: boolean; undo(): boolean; redo(): boolean; destroy(): void;
  }

  interface UIDrag { x: number; y: number; dx: number; dy: number; vx: number; vy: number; event: PointerEvent }

  interface UICompareItem { src?: string; type?: string; mime?: string; label?: string; name?: string; alt?: string; poster?: string; width?: number; height?: number }
  type UICompareMode = 'slide' | 'side' | 'over' | 'flicker' | 'difference';
  interface UICompareOptions {
    items?: (string | UICompareItem)[]; mode?: UICompareMode; modes?: UICompareMode[]; labels?: [string, string]; /** Where the divider stands, 0 to 100. */ at?: number; /** 'y': the divider lies flat, the first above it. */ along?: 'x' | 'y'; /** ms between two turns. */ pace?: number;
    /** The wheel zooms without Ctrl. */ wheel?: boolean; autoplay?: boolean; loop?: boolean; tools?: boolean; onMode?: (mode: UICompareMode) => void;
  }
  interface UICompare { readonly node: HTMLElement; get items(): UICompareItem[]; set items(items: (string | UICompareItem)[]); mode: UICompareMode; at: number; zoom: number; swap(): void; play(): void; pause(): void; seek(seconds: number): void; destroy(): void }
  type UICropTool = 'crop' | 'light' | 'mask' | 'file';
  type UICropShape = 'free' | 'original' | 'square' | 'circle' | `${number}:${number}`;
  type UICropType = 'image/jpeg' | 'image/png' | 'image/webp';
  interface UICropSize { width?: number; height?: number; /** The longer side. */ long?: number }
  /** Plain numbers: turn by quarters, flip, turn by `angle`, cut at x, y (from the corner of the picture as it lies then), `matrix` for the colours, `size`. */
  interface UICropEdit {
    turn: 0 | 90 | 180 | 270; flipX: boolean; flipY: boolean; angle: number; x: number; y: number; width: number; height: number; shape: UICropShape;
    light: number; contrast: number; colour: number; warmth: number; /** Three rows of red, green, blue and what is added, or null. */ matrix: number[] | null; original: { width: number; height: number }; size: { width: number; height: number };
  }
  type UICropStroke = { size: number; soft: number; erase: boolean; fill: boolean; points: number[] } | { invert: true };
  interface UICropResult { blob: Blob; mask: Blob | null; edit: UICropEdit; strokes: UICropStroke[] }
  interface UICropOptions extends UICropSize {
    src: string | Blob | HTMLImageElement | HTMLCanvasElement | ImageBitmap; tools?: UICropTool[]; tool?: UICropTool; shapes?: UICropShape[]; shape?: UICropShape; edit?: Partial<UICropEdit>; strokes?: UICropStroke[];
    type?: UICropType; quality?: number; maskAs?: 'white' | 'black' | 'clear'; brush?: number; soft?: number; wheel?: boolean; onChange?: (edit: UICropEdit) => void;
  }
  interface UICrop {
    readonly node: HTMLElement; readonly ready: Promise<void>; get edit(): UICropEdit; set edit(edit: Partial<UICropEdit>); strokes: UICropStroke[]; tool: UICropTool; shape: UICropShape; readonly canUndo: boolean; readonly canRedo: boolean;
    turn(way?: 1 | -1): void; flip(upDown?: boolean): void; undo(): void; redo(): void; reset(): void; load(src: UICropOptions['src']): Promise<void>;
    blob(ask?: UICropSize & { type?: UICropType; quality?: number }): Promise<Blob>; mask(ask?: UICropSize & { as?: 'white' | 'black' | 'clear'; whole?: boolean; type?: UICropType }): Promise<Blob | null>; result(): Promise<UICropResult>; destroy(): void;
  }
  /** What is chosen: everything there is but `except`, or `ids`. */
  type UIGalleryChosen = { all: true; except: string[] } | { all: false; ids: string[] };
  interface UIGalleryItem extends UIViewerItem {
    id?: string | number; /** Of the picture itself: with them nothing moves while pictures load. */ width?: number; height?: number;
    caption?: string; meta?: string; date?: string | number | Date; seconds?: number; srcset?: string;
    /** Shown until the small picture is there: a colour, or a tiny picture that is drawn blurred. */ color?: string; blur?: string;
    badges?: (string | { text?: string; icon?: UIIconName; label?: string; kind?: 'accent' | 'success' | 'warning' | 'danger' } | Node)[];
    /** Not there yet, or never: a tile with `note` instead of a picture, which does not open. */ state?: 'busy' | 'failed';
    /** Your own drawing in place of the picture. */ face?: (item: any) => Node;
  }
  interface UIGalleryAction<Item> { id?: string; label: string; icon?: UIIconName; danger?: boolean; disabled?: boolean; /** Choosing goes on afterwards. */ keep?: boolean; /** Such as 'Delete'. */ key?: string; run: (items: Item[], gallery: UIGallery<Item>, chosen: UIGalleryChosen) => unknown }
  type UIGalleryLayout = 'square' | 'rows' | 'columns' | 'strip';
  interface UIGalleryOptions<Item> {
    items?: (Item | string)[] | Promise<(Item | string)[]> | (() => (Item | string)[] | Promise<(Item | string)[]>);
    source?: (ask: { offset: number; limit: number; cursor: unknown; signal: AbortSignal }) => Promise<Item[] | { items: Item[]; total?: number; next?: unknown }>; page?: number;
    layout?: UIGalleryLayout; size?: number; gap?: number; shape?: number; fit?: 'cover' | 'contain'; name?: string;
    captions?: 'below' | 'over' | false; caption?: (item: Item) => string | (string | null | undefined)[] | Node;
    tools?: (item: Item) => ({ label: string; icon?: UIIconName; danger?: boolean; disabled?: boolean; href?: string; download?: string; run?: (item: Item, gallery: UIGallery<Item>) => unknown } | null | false)[];
    group?: 'day' | 'month' | false | ((item: Item) => string); groupLabel?: (key: string) => string; play?: 'hover';
    select?: boolean; actions?: UIGalleryAction<Item>[] | ((items: Item[]) => UIGalleryAction<Item>[]); onSelect?: (items: Item[], chosen: UIGalleryChosen) => void; /** false: no Compare for two chosen ones. */ compare?: boolean; /** false: two fingers do not change the size. */ pinch?: boolean;
    onOpen?: (item: Item, event?: Event) => boolean | void; viewer?: Partial<Parameters<NonNullable<UIComponentsApi['viewer']>>[0]>;
    sort?: boolean; onOrder?: (change: { ids: string[]; index: number; order: string[] }) => void;
    empty?: string | Node | { icon?: UIIconName; title?: string; text?: string; action?: { label: string; onClick?: () => void; href?: string } };
  }
  interface UIGallery<Item = any> {
    readonly node: HTMLElement; get items(): Item[]; set items(items: (Item | string)[] | Promise<(Item | string)[]>); readonly total: number; layout: UIGalleryLayout; size: number;
    get selected(): Item[]; set selected(ids: (string | number)[]); selecting: boolean; readonly chosen: UIGalleryChosen;
    add(items: Item | Item[], where?: 'start' | 'end'): void; update(id?: string | number, more?: Partial<Item>): void; remove(ids: string | number | (string | number)[]): void;
    open(id: string | number): void; /** Bring one into sight. */ show(id: string | number, focus?: boolean): void; itemAt(node: Element): Item | null; tileOf(id: string | number): HTMLElement | null;
    reload(): void; loading(): void; fail(why?: Error | { title?: string; text?: string; details?: unknown; retry?: () => unknown }): void; destroy(): void;
  }

  interface UIViewerAction { id: string; label: string; icon?: string; danger?: boolean; keep?: boolean }
  interface UIViewerItem {
    /** The address; only an item with `render` can do without. */
    src?: string;
    /** What it is; without it: `render`, `video`, `mime`, then the ending of the address or name decide, else a picture. */
    type?: 'image' | 'video' | 'audio' | 'pdf' | 'page' | 'view' | 'file';
    mime?: string; size?: number; /** A line of the app's own on a card. */ note?: string; thumb?: string; poster?: string; href?: string; name?: string; alt?: string; video?: boolean; loop?: boolean;   // a video repeats unless false
    /** For something of your own (a text, a table): the node to show, or a promise of it. */
    render?(data: any, item: UIViewerItem): Node | null | Promise<Node | null>;
    /** The rights of a `page`, as in the attribute of an iframe. */
    sandbox?: string;
    text?: string; textLabel?: string; copyLabel?: string; details?: { label: string; value: string }[]; data?: unknown;
  }

  interface Window {
    UITheme: UIThemeApi;
    UIComponents: UIComponentsApi;
    UI_THEME_MANIFEST?: Partial<{
      themes: string[];
      default: string;
      defaultDark: string;
      defaultLight: string;
      storageKey: string;
      families: boolean;
      legacy: { key: string; map: Record<string, string> };
      mirrorAttr: string;
      fontsHref: string;
      printTheme: string;
    }>;
  }

  interface DocumentEventMap {
    'ui-menu': CustomEvent<{ open: boolean; menu: { node: HTMLElement; close(): void } }>;
    'ui-theme-change': CustomEvent<UIThemeChange>;
    'ui-toast': CustomEvent<{ message: string; kind: 'info' | 'success' | 'warning' | 'danger'; time: number }>;
  }
}
