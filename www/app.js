    import { normalizeLandmarks, prepareSequenceModel, predictSequenceModel, embedSamples, blendPrototypes, isHolisticSample, createLandmarkPipeline, createSignStabilizer, createSentenceStore } from './lib/core.js?v=33';
    import { probeWebGL2Gpu, shouldDownscaleForGpu, getOverlayDpr, PERF_PROFILES, initialPerfTier, nextPerfTier } from './lib/gpu.js?v=33';

    // MediaPipe runs on the main thread: its WASM loader uses importScripts, which a module worker cannot run.
    let FilesetResolver = null, HandLandmarker = null, PoseLandmarker = null;

    const $ = (id) => document.getElementById(id);
    const SETTINGS_KEY = 'signbridge.settings.v1';
    const USE_TRAINED_MODEL = true;
    const HOLD_LOCK_MS = 350;
    const DEFAULT_SETTINGS = { lang:'en-IN', rate:0.92, threshold:0.82, autoSpeak:true, mirror:true };
    let role = 'User', cameraStream = null, facingMode = 'user', handLandmarker = null, poseLandmarker = null;
    let trackerReady = false, handGpuActive = false, poseGpuActive = false, gpuRenderer = '', gpuFallbackReason = '', lastPredictionAt = 0, lastNoHandUiAt = 0, cameraSessionId = 0;
    const detectorCanvas=document.createElement('canvas'); const detectorContext=detectorCanvas.getContext('2d',{alpha:false,desynchronized:true});
    const overlay=$('handOverlay');
    const overlayCtx=overlay?(overlay.getContext('2d',{desynchronized:true})||overlay.getContext('2d')):null;
    let cameraOn = false, muted = false, detectorCallback = null, fallbackRaf = null, lastVideoTime = -1, lastDetectAt = 0, lastDetectMs = 0, lastMpTimestamp = 0, lastPoseMpTimestamp = 0, posePending = false, smoothedPoints = [null,null], smoothedPose = null, poseTick = 0;
    // Cached: this was re-evaluated several times per video frame. iPadOS reports a desktop UA, so touch + coarse pointer counts too.
    const narrowQuery = window.matchMedia('(max-width: 760px)'), coarseQuery = window.matchMedia('(pointer: coarse)');
    const touchUa = /Android|iPhone|iPad|iPod/i.test(navigator.userAgent) || (navigator.maxTouchPoints > 1 && coarseQuery.matches);
    let mobileCached = narrowQuery.matches || touchUa;
    narrowQuery.addEventListener?.('change', () => { mobileCached = narrowQuery.matches || touchUa; });
    const isMobileDevice = () => mobileCached;
    let perfTier = initialPerfTier({ mobile: touchUa || narrowQuery.matches, cores: navigator.hardwareConcurrency });
    let perf = PERF_PROFILES[perfTier], frameCostEma = 0, frameCostSamples = 0;
    document.documentElement.dataset.perf = perfTier;
    let overlayW = 0, overlayH = 0;
    if (overlay && 'ResizeObserver' in window) new ResizeObserver(([entry]) => { overlayW = entry.contentRect.width; overlayH = entry.contentRect.height; }).observe(overlay);
    const isMirrored = () => settings.mirror && facingMode === 'user';
    let samples = [], isRecording = false, isCountdown = false, captureFrames = [], countdownInterval = null, activeCapture = null, captureStartedAt = 0;
    let editId = null, pendingPrediction = '', lastSpoken = '', lastSpokenAt = 0;
    let wordModel = null, wordModelReady = false, inferenceWorker = null, inferenceBusy = false, inferenceReqId = 0, landmarkPipeline = createLandmarkPipeline(), signStabilizer = createSignStabilizer();
    let guideData = null, guideCategories = ['All'], activeGuideCategory = 'All', activeGuideKey = '', guidePlaying = true, guideSpeed = 0.65, guideMirror = true, guideProgress = 0, guideLoopPauseUntil = 0, guideLastTick = 0, guideRaf = null;
    // /api/samples is the shared library (Cloudflare D1). Local IndexedDB is the offline cache.
    let apiReady = false, isAuthenticated = false, currentUser = null, oauthProviders = { google: false };
    let sentence = createSentenceStore({ cooldownMs: 450 });
    let settings = loadSettings();
    let recognition = null, toastTimer = null;

    function loadSettings(){
      try{ return {...DEFAULT_SETTINGS, ...JSON.parse(localStorage.getItem(SETTINGS_KEY)||'{}')}; }
      catch{ return {...DEFAULT_SETTINGS}; }
    }
    function saveSettings(){ localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings)); applySettings(); }
    function syncVoiceUi(){
      const active=settings.autoSpeak && !muted;
      const btn=$('voiceToggle'), icon=$('voiceIcon');
      btn.classList.toggle('is-active',active);
      btn.classList.toggle('is-muted',!active);
      $('voiceToggleLabel').textContent=active?'Auto-speak':'Muted';
      if(icon){
        icon.innerHTML=active
          ?'<path d="M11 5 6 9H3v6h3l5 4zM15.5 8.5a5 5 0 0 1 0 7"/>'
          :'<path d="M11 5 6 9H3v6h3l5 4z"/><line x1="22" y1="9" x2="16" y2="15"/><line x1="16" y1="9" x2="22" y2="15"/>';
      }
    }
    function syncCameraUi(){
      const toggle=$('cameraToggle'), icon=$('cameraToggleIcon'), flip=$('switchCamera');
      if(toggle){
        toggle.classList.toggle('is-playing',cameraOn);
        toggle.classList.toggle('is-paused',!cameraOn);
        $('cameraToggleLabel').textContent=cameraOn?'Pause':'Start';
      }
      if(icon){
        icon.innerHTML=cameraOn
          ?'<rect x="6" y="4" width="4" height="16" rx="1"/><rect x="14" y="4" width="4" height="16" rx="1"/>'
          :'<polygon points="7 4 19 12 7 20 7 4" fill="currentColor" stroke="none"/>';
      }
      if(flip) flip.classList.toggle('is-flipped',facingMode==='environment');
    }
    function applySettings(){
      const video=$('cameraVideo');
      if(video) video.style.transform=isMirrored()?'scaleX(-1)':'none';
      $('setLang').value=settings.lang; $('setRate').value=settings.rate; $('setThreshold').value=Math.round(settings.threshold*100);
      $('rateValue').textContent=settings.rate.toFixed(2); $('thresholdValue').textContent=Math.round(settings.threshold*100);
      $('setAutoSpeak').checked=settings.autoSpeak; $('setMirror').checked=settings.mirror;
      $('replyLangBadge').textContent=settings.lang;
      $('profLang').textContent=settings.lang;
      syncVoiceUi();
    }

    function openLocalDb(){return new Promise((resolve,reject)=>{const req=indexedDB.open('SignBridgeLocal',1);req.onupgradeneeded=()=>{if(!req.result.objectStoreNames.contains('samples'))req.result.createObjectStore('samples');};req.onsuccess=()=>resolve(req.result);req.onerror=()=>reject(req.error);});}
    async function loadSamples(){try{const db=await openLocalDb();const value=await new Promise((resolve,reject)=>{const r=db.transaction('samples').objectStore('samples').get('all');r.onsuccess=()=>resolve(r.result);r.onerror=()=>reject(r.error);});db.close();if(Array.isArray(value))return value;}catch(e){}try{const old=JSON.parse(localStorage.getItem('signbridge.samples.v1')||'[]');return Array.isArray(old)?old:[];}catch{return [];}}
    async function saveSamples(){try{const db=await openLocalDb();await new Promise((resolve,reject)=>{const tx=db.transaction('samples','readwrite');tx.objectStore('samples').put(samples,'all');tx.oncomplete=resolve;tx.onerror=()=>reject(tx.error);});db.close();}catch(e){console.warn('Local sample cache save failed',e);toast('Local storage is full. Try a shorter recording.');}syncPrototypes();}
    function toast(message){
      const t=$('toast'); t.textContent=message; t.classList.add('show');
      clearTimeout(toastTimer);
      toastTimer=setTimeout(()=>{ if(!document.hidden) t.classList.remove('show'); },2400);
    }
    document.addEventListener('visibilitychange',()=>{ if(!document.hidden&&$('toast').classList.contains('show')){ clearTimeout(toastTimer); toastTimer=setTimeout(()=>$('toast').classList.remove('show'),1800); } });

    function haptic(ms=10){ try{ if(navigator.userActivation?.hasBeenActive!==false) navigator.vibrate?.(ms); }catch{} }
    function syncProfileUi(){
      const isAdminRole = role==='Admin';
      const displayName = currentUser?.name || (isAdminRole ? 'Admin' : 'Guest');
      const displayEmail = currentUser?.email || '';
      $('menuAvatar').textContent=displayName.slice(0,1).toUpperCase();
      $('menuUserName').textContent=displayName;
      $('menuUserSub').textContent=displayEmail || (isAdminRole?'Manage & sync sign samples':'On-device ISL translator');
      $('menuRoleBadge').textContent=isAdminRole?'Admin':(currentUser?'Signed in':'Guest');
      $('menuLoginLabel').textContent=(isAuthenticated||isAdminRole)?'Sign out':'Sign in / Register';
      $('profRole').textContent=isAdminRole?`${displayName} (Admin)`:displayName;
      $('profEmail').textContent=displayEmail || 'Not set';
      $('profSamples').textContent=String(samples.length);
      $('profCloud').textContent=apiReady?'Connected':'Local only';
      const profGpu=$('profGpu');
      if(profGpu){
        if(!trackerReady) profGpu.textContent='Initializing…';
        else if(handGpuActive) profGpu.textContent=gpuRenderer?`GPU (WebGL2 · ${gpuRenderer})`:'GPU (WebGL2)';
        else profGpu.textContent=gpuFallbackReason?`CPU (${gpuFallbackReason})`:'CPU (WASM fallback)';
      }
      $('profileAuthBtn').textContent=(isAuthenticated||isAdminRole)?'Sign out':'Sign in';
    }
    function setRole(next){
      role=next;
      $('rolePill').textContent=next;
      document.body.classList.toggle('admin-mode',next==='Admin');
      if(next!=='Admin'&&$('adminPage').classList.contains('active')) showPage('translator');
      syncProfileUi();
    }
    function showPage(which){ if(which==='admin'&&role!=='Admin') which='translator'; $('translatorPage').classList.toggle('active',which==='translator'); $('adminPage').classList.toggle('active',which==='admin'); const slot=$(which==='admin'?'adminCameraSlot':'userCameraSlot'); if(slot && $('sharedCameraCard').parentElement!==slot) slot.appendChild($('sharedCameraCard')); }
    function showCameraError(title,sub){ handsShown=false; document.body.classList.remove('camera-live'); $('sharedCameraCard').classList.remove('is-live','has-hands'); $('cameraPlaceholder').style.display='flex'; $('cameraMessage').textContent=title; $('cameraSub').textContent=sub; $('enableCamera').style.display='inline-flex'; $('cameraStatus')&&($('cameraStatus').textContent='Off'); $('cameraDot')?.classList.remove('live'); syncCameraUi(); updateHoldBar('Camera paused','',0,false); }

    let holdState='';
    function updateHoldBar(word='',score='',progress=0,locking=false){
      // Called every prediction tick; skip DOM writes when nothing changed.
      const p=Math.max(0,Math.min(1,progress)).toFixed(3), key=`${word}|${score}|${p}|${locking}`;
      if(key===holdState) return;
      holdState=key;
      const hw=$('holdWord');
      hw.textContent=word||'Ready. Show a sign to the camera';
      hw.classList.toggle('locking',locking);
      $('holdMeter')?.classList.toggle('is-locking',locking);
      $('holdMeter')?.classList.toggle('is-matched',!locking&&Number(p)>=1);
      $('holdScore').textContent=score;
      $('holdBar').style.transform=`scaleX(${p})`;
    }

    async function startCamera(){
      cameraSessionId++;
      try{
        if(detectorCallback!==null&&$('cameraVideo').cancelVideoFrameCallback)$('cameraVideo').cancelVideoFrameCallback(detectorCallback);if(fallbackRaf!==null)cancelAnimationFrame(fallbackRaf);detectorCallback=null;fallbackRaf=null;cameraOn=false;
        if(cameraStream) cameraStream.getTracks().forEach(t=>t.stop());
        const baseConstraints={
          width:{ideal:perf.captureWidth},
          height:{ideal:perf.captureHeight},
          frameRate:{ideal:Math.min(30,perf.maxFps),max:perf.maxFps}
        };
        try{
          cameraStream=await navigator.mediaDevices.getUserMedia({video:{...baseConstraints,facingMode:{exact:facingMode}},audio:false});
        }catch{
          cameraStream=await navigator.mediaDevices.getUserMedia({video:{...baseConstraints,facingMode},audio:false});
        }
        const trackFacing=cameraStream.getVideoTracks()[0]?.getSettings?.().facingMode;
        if(trackFacing==='environment'||trackFacing==='user') facingMode=trackFacing;
        const video=$('cameraVideo');
        video.style.transform=isMirrored()?'scaleX(-1)':'none';
        video.srcObject=cameraStream; await video.play(); cameraOn=true;if(perfLog) perfLog.marks.cameraOn=performance.now();
        $('cameraPlaceholder').style.display='none'; $('sharedCameraCard').classList.add('is-live'); document.body.classList.add('camera-live'); $('cameraStatus')&&($('cameraStatus').textContent='Live'); $('cameraDot')?.classList.add('live'); syncCameraUi();
        updateHoldBar(trackingLive?'Ready. Show a sign to the camera':trackingStage,'',0,false);
        startDetection();
      }catch(err){ showCameraError(err.name==='NotAllowedError'?'Camera permission needed':'Camera not available', 'Allow camera access in your browser, then try again.'); }
    }
    function stopCamera(){ cameraSessionId++; drawHand(null); cameraOn=false; handsShown=false; document.body.classList.remove('camera-live'); $('sharedCameraCard').classList.remove('is-live','has-hands'); if(detectorCallback!==null&&$('cameraVideo').cancelVideoFrameCallback)$('cameraVideo').cancelVideoFrameCallback(detectorCallback); if(fallbackRaf!==null)cancelAnimationFrame(fallbackRaf); detectorCallback=null;fallbackRaf=null; if(cameraStream) cameraStream.getTracks().forEach(t=>t.stop()); cameraStream=null; $('cameraVideo').srcObject=null; $('cameraPlaceholder').style.display='flex'; $('cameraMessage').textContent='Camera paused'; $('cameraSub').textContent='Turn the camera back on to translate signs.'; $('enableCamera').style.display='inline-flex'; $('cameraStatus')&&($('cameraStatus').textContent='Paused'); $('cameraDot')?.classList.remove('live'); syncCameraUi(); updateHoldBar('Camera paused','',0,false); }

    // The .task models are zip files Cloudflare will not compress; the .gz copies are ~25% smaller.
    // A gzip body (magic 1f 8b) is unpacked here; a host that already decoded it is fine too.
    async function readWithProgress(res,onProgress){
      if(!onProgress||!res.body) return new Uint8Array(await res.arrayBuffer());
      const total=Number(res.headers.get('content-length'))||0, reader=res.body.getReader(), parts=[];
      let got=0;
      for(;;){ const {done,value}=await reader.read(); if(done) break; parts.push(value); got+=value.length; onProgress(got,total); }
      const out=new Uint8Array(got); let o=0;
      for(const part of parts){ out.set(part,o); o+=part.length; }
      return out;
    }
    async function fetchModelAsset(name,priority='auto',onProgress=null){
      const url=new URL(`./vendor/${name}`,import.meta.url).href;
      if(typeof DecompressionStream==='function'){
        try{
          const res=await fetch(`${url}.gz`,{priority});
          if(res.ok){
            const buf=await readWithProgress(res,onProgress);if(perfLog) perfLog.marks[name+':fetched']=performance.now();
            if(buf[0]!==0x1f||buf[1]!==0x8b) return buf;
            const out=new Uint8Array(await new Response(new Blob([buf]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());if(perfLog) perfLog.marks[name+':unzipped']=performance.now();return out;
          }
        }catch(e){ console.warn('Compressed model unavailable, loading the plain file',name,e); }
      }
      const res=await fetch(url,{priority});
      if(!res.ok) throw new Error(`${name}: HTTP ${res.status}`);
      return readWithProgress(res,onProgress);
    }
    // Until the first hand result the hold bar says what tracking is doing (download, then GPU warm-up).
    let trackingLive=false, trackingStage='Loading hand tracking…';
    function showTrackingStage(text){
      trackingStage=text;
      if(cameraOn&&!trackingLive) updateHoldBar(text,'',0,false);
    }
    // A landmarker's first GPU run compiles its shaders and blocks the page for seconds. The pose model arrives
    // while the user may already be signing, so its first run waits until no hands are in view (nothing to
    // track then), or 10 s at most. It runs on the live frame so both pose stages compile.
    async function warmPoseWhenIdle(landmarker){
      const until=performance.now()+10000;
      while(performance.now()<until&&(handsShown||performance.now()-lastHandsAt<600)) await new Promise(r=>setTimeout(r,200));
      const video=$('cameraVideo');
      const src=cameraOn&&video.readyState>=2&&video.videoWidth?video:Object.assign(document.createElement('canvas'),{width:64,height:64});
      const ts=Math.max(lastPoseMpTimestamp+1,Math.round(performance.now()));
      lastPoseMpTimestamp=ts;
      try{ landmarker.detectForVideo(src,ts); }catch(e){ console.warn('Pose warm-up frame failed',e); }
      if(perfLog) perfLog.marks.poseWarm=performance.now();
    }
    async function initHands(){
      try{
        const mb=(n)=>(n/1048576).toFixed(1);
        const handAssetPromise=fetchModelAsset('hand_landmarker.task','high',(got,total)=>showTrackingStage(total?`Loading hand tracking… ${mb(got)} / ${mb(total)} MB`:`Loading hand tracking… ${mb(got)} MB`)); // download alongside the WASM
        ({FilesetResolver,HandLandmarker,PoseLandmarker}=await import('./vendor/mediapipe/vision_bundle.mjs'));
        const wasmRoot=new URL('./vendor/mediapipe/wasm',import.meta.url).href;
        const vision=await FilesetResolver.forVisionTasks(wasmRoot);if(perfLog) perfLog.marks.fileset=performance.now();
        const handAsset=await handAssetPromise;
        const handCommon={runningMode:'VIDEO',numHands:2,minHandDetectionConfidence:.45,minHandPresenceConfidence:.45,minTrackingConfidence:.4};
        const handGpu=probeWebGL2Gpu();
        gpuRenderer=handGpu.renderer||'';
        let handSwapPromise=null;
        const swapHandLandmarker=async(useGpu)=>{
          const next=useGpu
            ? await HandLandmarker.createFromOptions(vision,{...handCommon,canvas:handGpu.canvas,baseOptions:{modelAssetBuffer:handAsset,delegate:'GPU'}})
            : await HandLandmarker.createFromOptions(vision,{...handCommon,baseOptions:{modelAssetBuffer:handAsset}});
          const prev=handLandmarker;
          handLandmarker=next;
          handGpuActive=useGpu;
          if(prev && prev!==next) try{ prev.close(); }catch{}
        };
        if(handGpu.supported){
          try{
            await swapHandLandmarker(true);
            gpuFallbackReason='';
            handGpu.canvas.addEventListener?.('webglcontextlost',(e)=>{
              e.preventDefault();
              handGpuActive=false;
              gpuFallbackReason='WebGL context lost';
              syncProfileUi();
              if(!handSwapPromise){
                handSwapPromise=swapHandLandmarker(false).catch(err=>console.warn('CPU hand fallback failed',err)).finally(()=>{ handSwapPromise=null; });
              }
            });
            handGpu.canvas.addEventListener?.('webglcontextrestored',()=>{
              if(!handSwapPromise){
                handSwapPromise=swapHandLandmarker(true)
                  .then(()=>{ gpuFallbackReason=''; syncProfileUi(); })
                  .catch(err=>console.warn('GPU hand restore failed',err))
                  .finally(()=>{ handSwapPromise=null; });
              }
            });
          }catch(gpuError){
            gpuFallbackReason='GPU delegate init failed';
            console.warn('Hand GPU delegate unavailable; using CPU.',gpuError);
            await swapHandLandmarker(false);
          }
        }else{
          gpuFallbackReason=handGpu.reason||'WebGL2 unsupported';
          console.warn('Hand WebGL2 GPU preflight failed:',gpuFallbackReason);
          await swapHandLandmarker(false);
        }
        // The first detection blocks the page for seconds (GPU warm-up): paint the stage message before it.
        showTrackingStage('Starting hand tracking…');
        await new Promise(r=>requestAnimationFrame(()=>setTimeout(r,0)));
        trackerReady=true;if(perfLog) perfLog.marks.trackerReady=performance.now();
        syncProfileUi();
        // Load pose tracker in the background so two-hand tracking starts immediately
        if(PoseLandmarker){
          const poseAsset=await fetchModelAsset('pose_landmarker_lite.task');
          const poseCommon={runningMode:'VIDEO',numPoses:1,minPoseDetectionConfidence:.45,minPosePresenceConfidence:.45,minTrackingConfidence:.45};
          const poseGpu=probeWebGL2Gpu();
          let poseSwapPromise=null;
          const swapPoseLandmarker=async(useGpu)=>{
            const next=useGpu
              ? await PoseLandmarker.createFromOptions(vision,{...poseCommon,canvas:poseGpu.canvas,baseOptions:{modelAssetBuffer:poseAsset,delegate:'GPU'}})
              : await PoseLandmarker.createFromOptions(vision,{...poseCommon,baseOptions:{modelAssetBuffer:poseAsset}});
            await warmPoseWhenIdle(next);
            const prev=poseLandmarker;
            poseLandmarker=next;
            poseGpuActive=useGpu;
            if(prev && prev!==next) try{ prev.close(); }catch{}
          };
          const startPose=poseGpu.supported
            ? swapPoseLandmarker(true)
                .then(()=>{
                  poseGpu.canvas.addEventListener?.('webglcontextlost',(e)=>{
                    e.preventDefault();
                    poseGpuActive=false;
                    if(!poseSwapPromise){
                      poseSwapPromise=swapPoseLandmarker(false).catch(()=>{}).finally(()=>{ poseSwapPromise=null; });
                    }
                  });
                  poseGpu.canvas.addEventListener?.('webglcontextrestored',()=>{
                    if(!poseSwapPromise){
                      poseSwapPromise=swapPoseLandmarker(true).catch(()=>{}).finally(()=>{ poseSwapPromise=null; });
                    }
                  });
                })
                .catch(()=>swapPoseLandmarker(false))
            : swapPoseLandmarker(false);
          startPose.catch(poseErr=>console.warn('Pose tracker unavailable; running hand-only fallback.',poseErr));
        }
      }catch(error){
        console.error(error);
        showTrackingStage('Hand tracking unavailable. Reload the page.');
        toast('Hand tracking unavailable · Reload the page.');
      }
    }
    function updateModelHint(){}
    function initInferenceWorker(modelJson,modelBin){
      if(typeof Worker==='undefined') return false;
      try{
        const worker=new Worker('./lib/inference-worker.js?v=33',{type:'module'});
        worker.addEventListener('message',(event)=>{
          const msg=event.data;
          if(!msg) return;
          if(msg.type==='ready'){
            if(msg.ok){ wordModelReady=true; inferenceWorker=worker; syncPrototypes(); }
            else { worker.terminate(); }
            return;
          }
          if(msg.type==='result'){
            if(msg.id!==inferenceReqId) return;
            inferenceBusy=false;
            if(!cameraOn||isRecording||isCountdown||!landmarkPipeline.window().length) return;
            handleSequencePrediction(msg.pred,performance.now());
          }
        });
        worker.addEventListener('error',()=>{
          inferenceBusy=false;
          if(inferenceWorker===worker) inferenceWorker=null;
          worker.terminate();
        });
        const binCopy=modelBin.slice(0);
        worker.postMessage({type:'init',modelJson,modelBin:binCopy},[binCopy]);
        return true;
      }catch{
        return false;
      }
    }
    // The guide index is small: show it without waiting for the model download.
    function loadGuideIndex(){
      fetch('./lib/signs.json').then(r=>r.ok?r.json():null).then(j=>{ if(j?.signs) initSignGuide(j); }).catch(()=>{});
    }
    async function initTrainedAssets(){
      try{
        const tasks=[
          USE_TRAINED_MODEL ? fetch('./lib/model.json').then(r=>r.ok?r.json():null).catch(()=>null) : Promise.resolve(null),
          USE_TRAINED_MODEL ? fetch('./lib/model.bin').then(r=>r.ok?r.arrayBuffer():null).catch(()=>null) : Promise.resolve(null),
        ];
        const [modelJson,modelBin]=await Promise.all(tasks);
        if(USE_TRAINED_MODEL && modelJson && modelBin){
          wordModel=prepareSequenceModel(modelJson,modelBin);
          if(wordModel) signStabilizer=createSignStabilizer({prefixWords:wordModel.prefixWords});
          wordModelReady=Boolean(wordModel);
          if(wordModel){ initInferenceWorker(modelJson,modelBin); populateLabelOptions(); syncPrototypes(); }
          updateModelHint();
        }
      }catch(e){
        console.warn('Could not load trained model/guide assets',e);
      }
    }
    function speak(text,{cancel=true}={}){
      if(!text||!('speechSynthesis'in window)) return;
      if(cancel) speechSynthesis.cancel();
      const u=new SpeechSynthesisUtterance(text);u.lang=settings.lang;u.rate=settings.rate;
      u.onstart=()=>$('speakNow').classList.add('speaking');
      u.onend=u.onerror=()=>$('speakNow').classList.remove('speaking');
      speechSynthesis.speak(u);
    }
    let renderedWordCount=0;
    function renderSentence(){
      const st=$('sentenceText'), chips=$('wordChips');
      const hasWords=sentence.words.length>0;
      st.textContent=sentence.text||'Start signing';
      st.classList.toggle('filled',hasWords);
      $('copySentence').disabled=!hasWords;
      $('undoWord').disabled=!hasWords;
      $('clearSentence').disabled=!hasWords;
      const grew=sentence.words.length>renderedWordCount;
      renderedWordCount=sentence.words.length;
      chips.innerHTML='';
      sentence.words.forEach((w,i)=>{
        const btn=document.createElement('button');
        btn.type='button'; btn.className=grew&&i===sentence.words.length-1?'word-chip enter':'word-chip'; btn.textContent=w;
        btn.title=`Speak "${w}"`;
        btn.addEventListener('click',()=>{ if(!muted) speak(w); haptic(8); });
        chips.append(btn);
      });
    }
    function speakSentence(){
      if(sentence.text){ speak(sentence.text); haptic(10); }
      else toast('Sign something first.');
    }
    let pendingSpeak=null;
    function scheduleSentenceSpeech(){
      if(!settings.autoSpeak||muted) return;
      clearTimeout(pendingSpeak);
      pendingSpeak=setTimeout(()=>{ if(sentence.text) speak(sentence.text); },1200);
    }
    function addWord(label,replaces=''){
      if(!(replaces?sentence.replaceLast(replaces,label):sentence.add(label))) return false;
      renderSentence(); scheduleSentenceSpeech(); haptic(14);
      const text=$('sentenceText');
      text.classList.remove('pop'); void text.offsetWidth; text.classList.add('pop');
      return true;
    }
    // ?perf=1 records tracking timings in window.__signlyPerf for the mobile benchmark; off otherwise.
    const perfLog=new URLSearchParams(location.search).has('perf')?{detections:[],draws:[],frames:[],longTasks:[],marks:{},firstHandsAt:0,presentedMt:0}:null;
    if(perfLog){
      window.__signlyPerf=perfLog;
      try{ new PerformanceObserver(l=>{ for(const e of l.getEntries()) perfLog.longTasks.push([e.startTime,e.duration]); }).observe({type:'longtask',buffered:true}); }catch{}
    }
    const perfWrists=(hands)=>[0,1].map(i=>hands?.[i]?[hands[i][0].x,hands[i][0].y]:null);
    const HAND_LINKS=[[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
    function drawHand(hands){
      const ctx=overlayCtx||overlay?.getContext('2d');
      if(!ctx)return;
      // ResizeObserver size avoids a forced layout read on every frame.
      const w=overlayW||overlay.clientWidth,h=overlayH||overlay.clientHeight,dpr=Math.min(perf.overlayDpr,getOverlayDpr(window.devicePixelRatio||1,isMobileDevice()));
      if(overlay.width!==Math.round(w*dpr)||overlay.height!==Math.round(h*dpr)){overlay.width=Math.round(w*dpr);overlay.height=Math.round(h*dpr);}
      ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);if(!hands||!hands.some(Boolean))return;
      if(perfLog){ const t=performance.now(); if(!perfLog.firstHandsAt) perfLog.firstHandsAt=t; perfLog.draws.push([t,perfLog.presentedMt,perfWrists(hands)]); }
      const video=$('cameraVideo'),vw=video.videoWidth||16,vh=video.videoHeight||9;
      const scale=Math.max(w/vw,h/vh),dw=vw*scale,dh=vh*scale,ox=(w-dw)/2,oy=(h-dh)/2;
      const mirrored=isMirrored();
      const px=x=>ox+(mirrored?1-x:x)*dw,py=y=>oy+y*dh;
      hands.forEach((points,handIndex)=>{if(!points)return;
        ctx.lineWidth=1.6;ctx.strokeStyle=handIndex===0?'rgba(255,255,255,0.84)':'rgba(147,197,253,0.84)';ctx.lineCap='round';ctx.lineJoin='round';
        ctx.beginPath();
        for(const [a,b] of HAND_LINKS){ctx.moveTo(px(points[a].x),py(points[a].y));ctx.lineTo(px(points[b].x),py(points[b].y));}
        ctx.stroke();
        ctx.fillStyle=handIndex===0?'#ffffff':'#93c5fd';
        ctx.beginPath();
        for(const pt of points){const x=px(pt.x),y=py(pt.y);ctx.moveTo(x+2.2,y);ctx.arc(x,y,2.2,0,Math.PI*2);}
        ctx.fill();
      });
    }
    // Calibration: recorded holistic samples re-rank the model only when it is unsure (see blendPrototypes).
    let mainPrototypes=[];
    function syncPrototypes(){
      if(!wordModel) return;
      const usable=samples.filter(isHolisticSample);
      if(inferenceWorker&&wordModelReady) inferenceWorker.postMessage({type:'samples',samples:usable});
      else mainPrototypes=embedSamples(wordModel,usable);
    }
    function resolveModelLabel(text){
      const key=String(text||'').trim().toLowerCase();
      if(!wordModel||!key) return null;
      for(const label of wordModel.labels){
        if(label===wordModel.backgroundLabel) continue;
        if(label.toLowerCase()===key||label.replace(/_/g,' ').toLowerCase()===key||String(wordModel.displayNames?.[label]||'').toLowerCase()===key) return label;
      }
      return null;
    }
    function populateLabelOptions(){
      const list=$('modelLabelOptions'); if(!list||!wordModel) return;
      list.innerHTML=wordModel.labels.filter(l=>l!==wordModel.backgroundLabel).map(l=>`<option value="${escapeHtml(displayLabel(l))}"></option>`).join('');
    }
    function renderGuesses(candidates){
      const row=$('guessRow'); if(!row) return;
      const list=(candidates||[]).filter(c=>c.probability>=0.12).slice(0,3);
      if(!list.length){ row.hidden=true; $('guessChips').replaceChildren(); return; }
      $('guessChips').replaceChildren(...list.map(c=>{
        const b=document.createElement('button');
        b.type='button'; b.className='small-btn guess-chip'; b.textContent=displayLabel(c.label);
        b.setAttribute('aria-label',`Add ${displayLabel(c.label)} to the sentence`);
        b.addEventListener('click',()=>{ addWord(displayLabel(c.label)); renderGuesses(null); signStabilizer.reset(); });
        return b;
      }));
      row.hidden=false;
    }
    function displayLabel(label){
      return wordModel?.displayNames?.[label] || guideData?.signs?.[label]?.display || String(label||'').replace(/_/g,' ');
    }
    function stabilizerOverrides(){
      // Strictness is an admin setting; everyone else gets the default.
      const s=Math.max(0.6,Math.min(0.95,(role==='Admin'?settings.threshold:DEFAULT_SETTINGS.threshold)||0.82));
      return {
        minConfidence: 0.28 + (s - 0.60) * 0.95,
        minMargin: 0.08 + (s - 0.60) * 0.40,
        maxEntropy: 2.85 - (s - 0.60) * 2.5,
        lockMs: Math.round(280 + (s - 0.60) * 450),
      };
    }
    function handleSequencePrediction(pred,now){
      if(!wordModel) return;
      const stab=pred?signStabilizer.step(pred.probs,wordModel.labels,wordModel.backgroundLabel,now,stabilizerOverrides()):{state:'uncertain',quality:0,progress:0};
      renderGuesses(stab.state==='uncertain'?stab.candidates:null);
      if(stab.state==='transition'){
        updateHoldBar('Transitioning between signs…','',0,false);
      }else if(stab.state==='holding'){
        updateHoldBar(`Holding "${displayLabel(stab.label)}"…`,`${stab.quality}%`,stab.progress,true);
      }else if(stab.state==='locked'){
        const shown=displayLabel(stab.label);
        updateHoldBar(`Matched "${shown}"`,`${stab.quality}%`,1,false);
        if(stab.commit){
          $('translationSub').textContent=`Locked "${shown}" · ${stab.quality}% confidence`;
          addWord(shown,stab.replaces?displayLabel(stab.replaces):'');
        }
      }else{
        const hint=stab.label?`${displayLabel(stab.label)} · ${stab.quality}%`:'Keep signing clearly';
        updateHoldBar('Hands detected. Keep signing',stab.label?`${stab.quality}%`:'',0,false);
        $('translationSub').textContent=hint;
      }
    }
    function applyLandmarkResult(rawHands,classes,poseLandmarks,aspect,now){
      if(!cameraOn)return;
      if(!trackingLive){ trackingLive=true; updateHoldBar('Ready. Show a sign to the camera','',0,false); }
      const piped=landmarkPipeline.step(rawHands,classes,poseLandmarks,aspect,now);
      if(perfLog) perfLog.detections.push([performance.now(),perfLog.frameMt,lastDetectMs,perfWrists(piped.hands)]);
      smoothedPoints=piped.hands;smoothedPose=piped.pose;
      drawHand(smoothedPoints);
      const handsNow=rawHands.length>0;
      if(handsNow!==handsShown){ handsShown=handsNow; $('sharedCameraCard').classList.toggle('has-hands',handsNow); }
      const features=normalizeLandmarks(smoothedPoints);
      if(features) lastHandsAt=now;
      if(isRecording&&piped.pushed){
        captureFrames.push(Array.from(piped.feature,v=>Math.round(v*1e5)/1e5));
        const elapsed=((performance.now()-captureStartedAt)/1000).toFixed(1);
        $('recordStatus').textContent=`Recording · ${elapsed}s · ${captureFrames.length} frames`;
      }
      if(now-lastPredictionAt>=95){
        lastPredictionAt=now;
        if(features&&!isRecording&&!isCountdown){
          if(USE_TRAINED_MODEL&&wordModel&&landmarkPipeline.window().length>=14){
            if(inferenceWorker&&wordModelReady){
              if(!inferenceBusy){
                inferenceBusy=true;
                inferenceWorker.postMessage({type:'predict',id:++inferenceReqId,frames:landmarkPipeline.window()});
              }
            }else{
              const pred=predictSequenceModel(wordModel,landmarkPipeline.window(),{returnProbs:true,returnEmbedding:mainPrototypes.length>0});
              if(pred?.embedding) pred.probs=blendPrototypes(pred.probs,pred.embedding,mainPrototypes,wordModel.labels);
              handleSequencePrediction(pred,now);
            }
          }else{
            pendingPrediction='';
            updateHoldBar('Hands detected. Keep signing','',0,false);
            $('translationSub').textContent=wordModel?'Keep signing clearly…':'Loading sign model…';
          }
        }else if(!features&&!isRecording&&!isCountdown&&now-lastHandsAt>=HAND_LOSS_RESET_MS){
          // A missed detection frame is common; only a sustained absence ends the sign (training never resets on brief gaps).
          const ended=signStabilizer.end(now);
          landmarkPipeline.clearWindow();pendingPrediction='';renderGuesses(null);
          if(ended) addWord(displayLabel(ended.label),ended.replaces?displayLabel(ended.replaces):'');
          updateHoldBar('Ready. Show a sign to the camera','',0,false);
          $('translationSub').textContent='Hold a sign briefly until it locks into the sentence.';
        }
      }
    }
    let handsShown=false, poseCostShare=0, lastHandsAt=-Infinity;
    const HAND_LOSS_RESET_MS=550;
    function detectorSize(video){
      const maxDim=perf.detectorMax;
      const vw=video.videoWidth||640,vh=video.videoHeight||480,scale=Math.min(1,maxDim/Math.max(vw,vh));
      return {width:Math.max(1,Math.round(vw*scale)),height:Math.max(1,Math.round(vh*scale))};
    }
    function processVideoFrame(now,metadata){
      const video=$('cameraVideo');
      if(!cameraOn||!trackerReady||video.readyState<2||!video.videoWidth)return;
      const videoTime=metadata?.mediaTime??video.currentTime;
      if(videoTime===lastVideoTime)return;
      const minInterval=lastDetectMs>28?Math.min(72,Math.round(lastDetectMs*1.2)):33;
      // Slack for frame-timing jitter: a 30 fps camera delivers frames ~33 ms apart, sometimes a little less.
      if(now-lastDetectAt<minInterval-6)return;
      lastVideoTime=videoTime;lastDetectAt=now;if(perfLog) perfLog.frameMt=videoTime;
      const t0=performance.now();
      const mobile=isMobileDevice();
      try{
        let cpuSource=null;
        const ensureScaledCanvas=()=>{
          if(cpuSource) return cpuSource;
          const size=detectorSize(video);
          if(detectorCanvas.width!==size.width||detectorCanvas.height!==size.height){detectorCanvas.width=size.width;detectorCanvas.height=size.height;}
          detectorContext.drawImage(video,0,0,size.width,size.height);
          cpuSource=detectorCanvas;
          return cpuSource;
        };
        const ts=Math.max(lastMpTimestamp+1,Math.round(performance.now()));
        lastMpTimestamp=ts;
        const downscaleGpu=shouldDownscaleForGpu(video,mobile);
        const handSrc=(handGpuActive&&!downscaleGpu)?video:ensureScaledCanvas();
        const result=handLandmarker.detectForVideo(handSrc,ts);
        poseTick++;
        const poseEvery=Math.max(perf.poseEvery,lastDetectMs>24?5:1);
        const handsFound=Boolean(result.landmarks?.length);
        if(!handsFound) poseCostShare=0;
        // Pose only feeds features while hands are visible; skipping it when idle saves heat and battery on phones.
        const wantPose=Boolean(poseLandmarker&&handsFound&&(poseTick%poseEvery===1||!smoothedPose));
        let poseRes=null;
        if(wantPose&&!mobile){
          const poseTs=Math.max(lastPoseMpTimestamp+1,ts);
          lastPoseMpTimestamp=poseTs;
          try{ poseRes=poseLandmarker.detectForVideo((poseGpuActive&&!downscaleGpu)?video:ensureScaledCanvas(),poseTs); }catch{}
        }
        applyLandmarkResult(result.landmarks||[],result.handedness||[],poseRes?.landmarks||null,video.videoWidth/video.videoHeight,now);
        if(wantPose&&mobile&&!posePending){
          posePending=true;
          const session=cameraSessionId;
          // Run pose in idle time between frames so it does not delay the next hand result.
          const runPose=()=>{
            posePending=false;
            if(!cameraOn||session!==cameraSessionId||!poseLandmarker||video.readyState<2)return;
            const p0=performance.now();
            try{
              const poseTs=Math.max(lastPoseMpTimestamp+1,Math.round(performance.now()));
              lastPoseMpTimestamp=poseTs;
              const src=(poseGpuActive&&!shouldDownscaleForGpu(video,true))?video:ensureScaledCanvas();
              const asyncPose=poseLandmarker.detectForVideo(src,poseTs);
              landmarkPipeline.updatePose(asyncPose?.landmarks||null,handsFound);smoothedPose=landmarkPipeline.pose;
            }catch{}
            poseCostShare=(performance.now()-p0)/poseEvery;
          };
          if(window.requestIdleCallback) requestIdleCallback(runPose,{timeout:60}); else setTimeout(runPose,0);
        }
      }catch(err){ console.warn('Detection frame skipped',err); }
      finally{ lastDetectMs=performance.now()-t0; trackFrameCost(lastDetectMs+(mobile?poseCostShare:0)); }
    }
    // Rolling detect cost; after enough samples, drop to a lighter tier if the device cannot keep up (also catches thermal throttling).
    function trackFrameCost(ms){
      frameCostEma=frameCostSamples?frameCostEma*0.92+ms*0.08:ms;
      if(++frameCostSamples<90||frameCostSamples%30) return;
      const next=nextPerfTier(perfTier,frameCostEma);
      if(next!==perfTier){
        perfTier=next; perf=PERF_PROFILES[next]; document.documentElement.dataset.perf=next;
        frameCostSamples=0;
      }
    }
    function startDetection(){
      drawHand(null);const video=$('cameraVideo');lastVideoTime=-1;lastDetectAt=0;lastPredictionAt=0;posePending=false;inferenceBusy=false;inferenceReqId++;smoothedPoints=[null,null];smoothedPose=null;landmarkPipeline.reset();signStabilizer.reset();
      const loop=(now,metadata)=>{if(!cameraOn)return;processVideoFrame(now,metadata);if(video.requestVideoFrameCallback)detectorCallback=video.requestVideoFrameCallback(loop);else fallbackRaf=requestAnimationFrame(t=>loop(t,{mediaTime:video.currentTime}));};
      if(video.requestVideoFrameCallback)detectorCallback=video.requestVideoFrameCallback(loop);else fallbackRaf=requestAnimationFrame(t=>loop(t,{mediaTime:video.currentTime}));
      const session=cameraSessionId; // a camera restart starts new loops; these stop
      if(perfLog&&video.requestVideoFrameCallback){ const shown=(n,m)=>{ perfLog.presentedMt=m.mediaTime; perfLog.frames.push([m.expectedDisplayTime,m.mediaTime]); if(cameraOn&&session===cameraSessionId) video.requestVideoFrameCallback(shown); }; video.requestVideoFrameCallback(shown); }
    }

    function renderSamples(){
      $('sampleCount').textContent=`(${samples.length})`;
      syncProfileUi();
      if(!samples.length){$('sampleList').innerHTML='<div class="empty-list">No samples yet. Record your first sign.</div>';return;}
      $('sampleList').innerHTML=samples.map(s=>`<div class="sample-row"><div style="min-width:0"><div class="sample-name">${escapeHtml(displayLabel(s.label))}</div><div class="sample-meta">${isHolisticSample(s)?`${(s.frames||[]).length.toLocaleString()} frames`:'Old format · record again'} · ${new Date(s.updatedAt).toLocaleDateString()}</div></div><div class="sample-actions"><button class="small-btn" data-edit="${s.id}">Edit</button><button class="danger-btn" data-delete="${s.id}">Delete</button></div></div>`).join('');
      $('sampleList').querySelectorAll('[data-edit]').forEach(b=>b.addEventListener('click',()=>openEdit(b.dataset.edit)));
      $('sampleList').querySelectorAll('[data-delete]').forEach(b=>b.addEventListener('click',()=>deleteSample(b.dataset.delete)));
    }
    function escapeHtml(s){return String(s).replace(/[&<>'"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;',"'":'&#39;','"':'&quot;'}[c]));}
    function openEdit(id){const s=samples.find(x=>x.id===id);if(!s)return;editId=id;$('editLabel').value=s.label;openModal($('editModal'));}
    async function deleteSample(id){
      const s=samples.find(x=>x.id===id);if(!s)return;if(!confirm(`Delete the sample “${s.label}”?`))return;
      if(apiReady&&isAuthenticated){
        try{await apiFetch(`./api/samples?id=${encodeURIComponent(id)}`,{method:'DELETE'});}
        catch(e){console.error(e);toast('Shared library delete failed. Local copy was kept.');return;}
      }
      samples=samples.filter(x=>x.id!==id);await saveSamples();renderSamples();toast('Sample deleted');
    }
    function beginCapture(replace=false){
      if(!cameraOn){toast('Turn on the camera before recording.');return;}
      if(!trackerReady){toast('Hand detection is still loading.');return;}
      if(isRecording||isCountdown)return;
      const typed=replace?$('editLabel').value.trim():$('newLabel').value.trim();
      if(!typed){toast('Enter a sign or word first.');(replace?$('editLabel'):$('newLabel')).focus();return;}
      const label=resolveModelLabel(typed);
      if(!label){toast(wordModel?'Pick a word from the list. Signly learns your style only for words it knows.':'The sign model is still loading.');return;}
      activeCapture={label,replace,id:replace?editId:null};captureFrames=[];isCountdown=true;let count=3;
      $('recordBtn').disabled=true;$('recordIndicator').classList.add('recording');$('recordCountdown').textContent=String(count);$('recordStatus').textContent='Get ready…';$('recordHelp').textContent='Recording starts after the countdown. Stop whenever you are finished.';
      $('stopCaptureBtn').classList.add('show');$('stopCaptureBtn').textContent='Cancel';
      if(replace) closeModal($('editModal'));
      countdownInterval=setInterval(()=>{count--;if(count>0){$('recordCountdown').textContent=String(count);}else{clearInterval(countdownInterval);countdownInterval=null;isCountdown=false;isRecording=true;captureStartedAt=performance.now();$('recordCountdown').textContent='REC';$('recordStatus').textContent='Recording · 0.0s · 0 frames';$('stopCaptureBtn').textContent='Stop & save';}},1000);
    }
    async function finishCapture(save=true){
      if(countdownInterval){clearInterval(countdownInterval);countdownInterval=null;}
      const wasRecording=isRecording;isRecording=false;isCountdown=false;
      $('recordBtn').disabled=false;$('recordIndicator').classList.remove('recording');$('recordCountdown').textContent='';$('stopCaptureBtn').classList.remove('show');$('recordStatus').textContent='Ready to record';$('recordHelp').textContent='3-second countdown, then record for as long as needed. Press Stop & save when finished.';
      if(!save||!wasRecording){captureFrames=[];activeCapture=null;toast('Recording cancelled');return;}
      if(captureFrames.length<8){captureFrames=[];activeCapture=null;toast('Not enough hand frames. Keep your hands and upper body in view and try again.');return;}
      const payload={id:activeCapture.id|| (crypto.randomUUID?crypto.randomUUID():String(Date.now())),label:activeCapture.label,frames:captureFrames.slice(-32),updatedAt:Date.now()};
      const existingIndex=samples.findIndex(x=>x.id===payload.id);if(existingIndex>=0)samples[existingIndex]=payload;else samples.push(payload);
      await saveSamples();renderSamples();$('newLabel').value='';
      if(apiReady&&role==='Admin'){try{await uploadCloudSample(payload);setCloudStatus('Shared library · saved online','ready');}catch(e){console.error(e);setCloudStatus('Shared library failed · saved on this device','error');toast('Saved on this device; the shared library upload failed.');activeCapture=null;captureFrames=[];return;}}
      toast('Sample saved');activeCapture=null;captureFrames=[];
    }
    function setCloudStatus(text,state){
      $('cloudStatus').textContent=text;
      $('cloudStatus').className='cloud-pill'+(state?' '+state:'');
    }
    async function apiFetch(path,options={}){
      const res=await fetch(path,{credentials:'same-origin',...options});
      if(!res.ok){
        let message='';
        try{message=(await res.json()).error||'';}catch{}
        throw new Error(message||`Request failed (${res.status})`);
      }
      return res;
    }
    async function refreshCloudSamples(){
      try{
        const data=await (await apiFetch('./api/samples')).json();
        const online=Array.isArray(data.samples)?data.samples:[];
        apiReady=true;
        const merged=new Map(samples.map(s=>[s.id,s]));
        for(const remote of online){
          const local=merged.get(remote.id);
          if(!local||(remote.updatedAt||0)>=(local.updatedAt||0)) merged.set(remote.id,remote);
        }
        samples=Array.from(merged.values());await saveSamples();renderSamples();
        setCloudStatus(`Shared library · ${online.length.toLocaleString()} sample(s)`,'ready');
      }catch(e){
        console.warn('Shared library unavailable',e);
        apiReady=false;
        setCloudStatus('Local only · database not connected','error');
        syncProfileUi();
      }
    }
    async function uploadCloudSample(sample){
      if(!isAuthenticated)throw new Error('Sign in as an administrator to upload samples.');
      await apiFetch('./api/samples',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(sample)});
    }
    async function loginAdmin(user,pass){
      const res=await fetch('./api/login',{
        method:'POST',
        credentials:'same-origin',
        headers:{'content-type':'application/json'},
        body:JSON.stringify({user,pass})
      });
      const data=await res.json().catch(()=>({}));
      if(res.ok)return data.user||{name:user,role:'Admin'};
      throw new Error(data.error||'Incorrect username or password.');
    }
    async function registerUser(name,email,password){
      const res=await fetch('./api/register',{
        method:'POST',
        credentials:'same-origin',
        headers:{'content-type':'application/json'},
        body:JSON.stringify({name,email,password})
      });
      const data=await res.json().catch(()=>({}));
      if(res.ok)return data.user||{name,email,role:'User'};
      throw new Error(data.error||'Could not create account.');
    }
    async function checkSession(){
      try{
        const res=await fetch('./api/login',{credentials:'same-origin'});
        if(!res.ok)return null;
        const data=await res.json();
        if(data?.providers) oauthProviders=data.providers;
        return data?.ok ? (data.user || { name: 'Admin', role: data.role || 'Admin' }) : null;
      }catch{return null;}
    }

    // Hamburger Dropdown Menu Controller
    const menuBtn=$('menuBtn'), menuDropdown=$('menuDropdown');
    function setMenuOpen(open){
      menuDropdown.classList.toggle('open',open);
      menuBtn.setAttribute('aria-expanded',String(open));
    }
    menuBtn.addEventListener('click',e=>{
      e.stopPropagation();
      setMenuOpen(!menuDropdown.classList.contains('open'));
      haptic(6);
    });
    document.addEventListener('click',e=>{
      if(menuDropdown.classList.contains('open') && !menuDropdown.contains(e.target) && e.target!==menuBtn){
        setMenuOpen(false);
      }
    });

    // Modals & Mobile Swipe-Down Sheets
    function openModal(backdrop){ setMenuOpen(false); backdrop.classList.add('show'); }
    function closeModal(backdrop){
      backdrop.classList.remove('show');
      if(backdrop.id==='guideModal') stopGuideAnimation();
      const m=backdrop.querySelector('.modal');
      if(m) m.style.transform='';
      if(backdrop.id==='loginModal'){
        $('adminPass').value=''; $('adminPass').type='password'; $('loginError').textContent='';
        $('regPass').value=''; $('regPass').type='password'; $('regError').textContent='';
      }
    }
    document.querySelectorAll('.modal-backdrop').forEach(backdrop=>{
      backdrop.addEventListener('click',e=>{ if(e.target===backdrop) closeModal(backdrop); });
      const modal=backdrop.querySelector('.modal');
      const grabber=backdrop.querySelector('.sheet-grabber');
      if(modal && grabber){
        let startY=0, startT=0, dy=0, dragging=false;
        grabber.addEventListener('pointerdown',e=>{
          if(window.innerWidth>760) return;
          dragging=true; startY=e.clientY; startT=performance.now(); dy=0;
          grabber.setPointerCapture(e.pointerId);
          modal.style.transition='none';
        });
        grabber.addEventListener('pointermove',e=>{
          if(!dragging) return;
          const raw=e.clientY-startY;
          dy=raw<0 ? (raw*180)/(180+Math.abs(raw))*0.45 : raw;
          modal.style.transform=`translateY(${dy}px)`;
        });
        const endDrag=()=>{
          if(!dragging) return;
          dragging=false;
          const elapsed=Math.max(1,performance.now()-startT);
          const velocity=dy/elapsed;
          modal.style.transition='';
          if(dy>90 || velocity>0.11){ closeModal(backdrop); haptic(8); }
          else modal.style.transform='';
        };
        grabber.addEventListener('pointerup',endDrag);
        grabber.addEventListener('pointercancel',endDrag);
      }
    });
    document.addEventListener('keydown',e=>{
      if(e.key==='Escape'){
        setMenuOpen(false);
        document.querySelectorAll('.modal-backdrop.show').forEach(closeModal);
      }
    });

    $('enableCamera').addEventListener('click',startCamera);
    $('cameraToggle').addEventListener('click',()=>cameraOn?stopCamera():startCamera());
    $('switchCamera').addEventListener('click',async()=>{facingMode=facingMode==='user'?'environment':'user';syncCameraUi();if(cameraOn)await startCamera();haptic(8);});
    $('voiceToggle').addEventListener('click',()=>{
      if(!settings.autoSpeak){
        settings.autoSpeak=true;
        muted=false;
        saveSettings();
      }else{
        muted=!muted;
        syncVoiceUi();
      }
      if(muted){speechSynthesis?.cancel();clearTimeout(pendingSpeak);}
      haptic(8);
    });
    $('speakNow').addEventListener('click',speakSentence);
    $('copySentence').addEventListener('click',async()=>{
      if(!sentence.text) return;
      let copied=false;
      try{
        if(navigator.clipboard?.writeText){ await navigator.clipboard.writeText(sentence.text); copied=true; }
      }catch{}
      if(!copied){
        try{
          const ta=document.createElement('textarea');
          ta.value=sentence.text; ta.setAttribute('readonly',''); ta.style.cssText='position:fixed;opacity:0;pointer-events:none';
          document.body.appendChild(ta); ta.select(); copied=document.execCommand('copy'); document.body.removeChild(ta);
        }catch{}
      }
      if(!copied){ toast('Copy failed'); return; }
      $('copySentence').textContent='Copied';
      haptic(8);
      setTimeout(()=>{ $('copySentence').textContent='Copy'; },1400);
    });
    window.addEventListener('offline',()=>toast('Offline. Translation still runs on this device'));
    window.addEventListener('online',()=>toast('Back online'));
    $('undoWord').addEventListener('click',()=>{ if(sentence.undo()){ renderSentence(); haptic(8); } });
    $('clearSentence').addEventListener('click',()=>{ sentence.clear(); renderSentence(); $('translationSub').textContent='Hold a sign briefly until it locks into the sentence.'; haptic(8); });

    // Settings
    $('menuSettings').addEventListener('click',()=>{applySettings();openModal($('settingsModal'));});
    $('settingsClose').addEventListener('click',()=>closeModal($('settingsModal')));
    $('setLang').addEventListener('change',e=>{settings.lang=e.target.value;saveSettings();});
    $('setRate').addEventListener('input',e=>{settings.rate=Number(e.target.value);saveSettings();});
    $('setThreshold').addEventListener('input',e=>{settings.threshold=Number(e.target.value)/100;saveSettings();});
    $('setAutoSpeak').addEventListener('change',e=>{settings.autoSpeak=e.target.checked;saveSettings();});
    $('setMirror').addEventListener('change',e=>{settings.mirror=e.target.checked;saveSettings();});

    // Two-way reply
    function setListeningUi(on){
      $('micToggle').classList.toggle('is-listening',on);
      $('replyMicBtn').classList.toggle('is-listening',on);
      $('micToggleLabel').textContent=on?'Listening…':'Speak reply';
      $('replyMicLabel').textContent=on?'Listening…':'Speak reply';
    }
    function showReplyText(text){
      const clean=String(text||'').trim();
      if(!clean) return;
      $('heardText').textContent=clean;
      $('heardLine').hidden=false;
      if(!$('replyModal').classList.contains('show')) openModal($('replyModal'));
    }
    $('menuReply').addEventListener('click',()=>openModal($('replyModal')));
    $('replyClose').addEventListener('click',()=>closeModal($('replyModal')));
    function toggleListening(){
      const SR=window.SpeechRecognition||window.webkitSpeechRecognition;
      if(!SR){
        $('replyForm').hidden=false;
        $('replyInput').focus();
        toast('Voice input unavailable in this browser. Type your reply below.');
        return;
      }
      if(recognition){try{recognition.stop();}catch{}recognition=null;setListeningUi(false);return;}
      recognition=new SR();
      recognition.lang=settings.lang;
      recognition.interimResults=true;
      recognition.continuous=false;
      recognition.onresult=event=>{
        let text='';
        for(const result of event.results)text+=result[0].transcript;
        showReplyText(text);
      };
      recognition.onerror=event=>{if(event.error!=='aborted')toast('Microphone unavailable. You can type your reply below.');setListeningUi(false);};
      recognition.onend=()=>{recognition=null;setListeningUi(false);};
      try{recognition.start();setListeningUi(true);haptic(8);}catch{recognition=null;setListeningUi(false);}
    }
    $('micToggle').addEventListener('click',toggleListening);
    $('replyMicBtn').addEventListener('click',toggleListening);
    $('replyTypeToggle').addEventListener('click',()=>{
      const f=$('replyForm'); f.hidden=!f.hidden;
      if(!f.hidden) $('replyInput').focus();
    });
    $('replyForm').addEventListener('submit',e=>{
      e.preventDefault();
      showReplyText($('replyInput').value);
      $('replyInput').value='';
      haptic(8);
    });
    $('clearReply').addEventListener('click',()=>{ $('heardText').textContent=''; $('heardLine').hidden=true; });

    // Profile, Sign in & Sign up (Google, Email, Admin)
    function switchAuthTab(mode){
      const isSignIn=mode==='signin';
      $('tabSignIn').classList.toggle('active',isSignIn);
      $('tabSignUp').classList.toggle('active',!isSignIn);
      $('tabSignIn').setAttribute('aria-selected',String(isSignIn));
      $('tabSignUp').setAttribute('aria-selected',String(!isSignIn));
      $('loginForm').hidden=!isSignIn;
      $('registerForm').hidden=isSignIn;
      $('loginError').textContent=''; $('regError').textContent='';
    }
    $('tabSignIn').addEventListener('click',()=>switchAuthTab('signin'));
    $('tabSignUp').addEventListener('click',()=>switchAuthTab('signup'));

    function triggerLoginFlow(){
      if(isAuthenticated||role==='Admin'){ $('logoutBtn').click(); setMenuOpen(false); return; }
      switchAuthTab('signin');
      $('adminPass').type='password'; $('regPass').type='password';
      openModal($('loginModal')); $('adminUser').focus();
    }
    $('menuLogin').addEventListener('click',triggerLoginFlow);
    $('menuProfile').addEventListener('click',()=>{ syncProfileUi(); openModal($('profileModal')); });
    $('menuAdmin').addEventListener('click',()=>{ setMenuOpen(false); showPage('admin'); renderSamples(); });
    $('teachBackBtn').addEventListener('click',()=>showPage('translator'));
    $('profileClose').addEventListener('click',()=>closeModal($('profileModal')));
    $('profileAuthBtn').addEventListener('click',()=>{ closeModal($('profileModal')); triggerLoginFlow(); });

    async function handleOAuthClick(provider){
      const errEl=$('registerForm').hidden ? $('loginError') : $('regError');
      if(oauthProviders[provider]){
        window.location.href=`./api/auth/${provider}`;
        return;
      }
      try{
        const res=await fetch(`./api/auth/${provider}`,{credentials:'same-origin'});
        if(res.redirected){ window.location.href=res.url; return; }
        const data=await res.json().catch(()=>({}));
        errEl.textContent=data.error||`${provider} sign-in is not configured on this server yet.`;
      }catch{
        errEl.textContent=`${provider} sign-in requires a connected server with OAuth credentials.`;
      }
    }
    $('googleLoginBtn').addEventListener('click',()=>handleOAuthClick('google'));


    $('loginCancel').addEventListener('click',()=>closeModal($('loginModal')));
    $('regCancel').addEventListener('click',()=>closeModal($('loginModal')));
    $('togglePass').addEventListener('click',()=>{
      const inp=$('adminPass'),show=inp.type==='password';
      inp.type=show?'text':'password';
      $('togglePass').setAttribute('aria-label',show?'Hide password':'Show password');
    });
    $('toggleRegPass').addEventListener('click',()=>{
      const inp=$('regPass'),show=inp.type==='password';
      inp.type=show?'text':'password';
      $('toggleRegPass').setAttribute('aria-label',show?'Hide password':'Show password');
    });
    $('loginForm').addEventListener('submit',async e=>{
      e.preventDefault();
      const user=$('adminUser').value.trim(),pass=$('adminPass').value,btn=$('loginSubmit');
      if(!user||!pass){$('loginError').textContent='Enter both email/username and password.';return;}
      btn.disabled=true;btn.textContent='Signing in…';$('loginError').textContent='';
      try{
        const u=await loginAdmin(user,pass);
        isAuthenticated=true; currentUser=u;
        closeModal($('loginModal'));$('adminUser').value='';
        if(u.role==='Admin'){
          setRole('Admin');renderSamples();$('syncLocalBtn').classList.add('show');
          if(apiReady)await refreshCloudSamples();
          toast('Signed in as admin');
        }else{
          setRole('User');
          toast(`Welcome, ${u.name}`);
        }
      }catch(err){
        $('loginError').textContent=err?.message||'Incorrect credentials.';
        $('adminPass').value='';
      }finally{
        btn.disabled=false;btn.textContent='Sign in';
      }
    });
    $('registerForm').addEventListener('submit',async e=>{
      e.preventDefault();
      const name=$('regName').value.trim(),email=$('regEmail').value.trim(),pass=$('regPass').value,btn=$('regSubmit');
      if(name.length<2){$('regError').textContent='Enter your name (at least 2 characters).';return;}
      if(!email.includes('@')){$('regError').textContent='Enter a valid email address.';return;}
      if(pass.length<8){$('regError').textContent='Password must be at least 8 characters.';return;}
      btn.disabled=true;btn.textContent='Creating…';$('regError').textContent='';
      try{
        const u=await registerUser(name,email,pass);
        isAuthenticated=true; currentUser=u;
        closeModal($('loginModal'));$('regName').value='';$('regEmail').value='';
        setRole('User');
        toast(`Account created · Welcome, ${u.name}`);
      }catch(err){
        $('regError').textContent=err?.message||'Registration failed.';
      }finally{
        btn.disabled=false;btn.textContent='Create account';
      }
    });
    $('logoutBtn').addEventListener('click',async()=>{
      isAuthenticated=false; currentUser=null;
      try{await fetch('./api/logout',{method:'POST',credentials:'same-origin'});}catch{}
      $('syncLocalBtn').classList.remove('show');setRole('User');showPage('translator');toast('Signed out');
    });

    $('exportSamples').addEventListener('click',()=>{
      if(!samples.length){toast('No samples to export.');return;}
      const blob=new Blob([JSON.stringify({version:1,exportedAt:new Date().toISOString(),samples},null,2)],{type:'application/json'});
      const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=`signbridge-samples-${new Date().toISOString().slice(0,10)}.json`;a.click();
      setTimeout(()=>URL.revokeObjectURL(a.href),1000);
    });
    $('importSamples').addEventListener('click',()=>$('importFile').click());
    $('importFile').addEventListener('change',async e=>{
      const file=e.target.files?.[0];e.target.value='';
      if(!file)return;
      try{
        const parsed=JSON.parse(await file.text());
        const incoming=Array.isArray(parsed)?parsed:parsed.samples;
        if(!Array.isArray(incoming))throw new Error('Not a SignBridge sample file');
        const byId=new Map(samples.map(s=>[s.id,s]));
        let added=0;
        for(const s of incoming){
          if(!s?.id||!s.label||!Array.isArray(s.frames)||!s.frames.length)continue;
          const existing=byId.get(s.id);
          if(!existing||(s.updatedAt||0)>=(existing.updatedAt||0)){byId.set(s.id,{id:s.id,label:String(s.label).slice(0,40),frames:s.frames,updatedAt:Number(s.updatedAt)||Date.now()});added++;}
        }
        samples=[...byId.values()];await saveSamples();renderSamples();toast(`Imported ${added} sample(s).`);
      }catch(err){console.error(err);toast('That file is not a valid sample export.');}
    });

    $('recordBtn').addEventListener('click',()=>beginCapture(false));
    $('syncLocalBtn').addEventListener('click',async()=>{
      if(!apiReady||!isAuthenticated){toast('Sign in as an admin with the shared library connected.');return;}
      const btn=$('syncLocalBtn');btn.disabled=true;btn.textContent='Syncing…';
      try{
        for(const sample of samples)await uploadCloudSample(sample);
        setCloudStatus(`Shared library · ${samples.length} sample(s) uploaded`,'ready');
        toast('Local samples uploaded');
      }catch(e){console.error(e);toast('Upload failed. Check your session and sample size.');}
      finally{btn.disabled=false;btn.textContent='Sync local samples';}
    });

    $('stopCaptureBtn').addEventListener('click',()=>finishCapture(isRecording));
    $('editCancel').addEventListener('click',()=>closeModal($('editModal')));
    $('saveEdit').addEventListener('click',async()=>{const s=samples.find(x=>x.id===editId),label=resolveModelLabel($('editLabel').value);if(!s||!label){toast('Pick a word from the list.');return;}s.label=label;s.updatedAt=Date.now();await saveSamples();if(apiReady&&role==='Admin'){try{await uploadCloudSample(s);}catch(e){console.error(e);toast('Updated locally; shared library update failed.');}}renderSamples();closeModal($('editModal'));toast('Sample updated');});
    $('replaceBtn').addEventListener('click',()=>beginCapture(true));

    // Sign Guide Controller (60fps holistic interpolation + instructions + teaching speed)
    function initSignGuide(data){
      guideData=data;
      const keys=Object.keys(data.signs||{});
      $('guideSubtitle').textContent=`Browse all ${keys.length} Indian Sign Language signs with slow-paced animations and step-by-step instructions.`;
      const cats=new Set();
      for(const k of keys) if(data.signs[k].category) cats.add(data.signs[k].category);
      guideCategories=['All',...Array.from(cats).sort()];
      renderGuideCategories();
      renderGuideList();
      if(!activeGuideKey && keys.length){
        selectGuideSign(data.signs.hello ? 'hello' : keys.sort()[0]);
      }
    }
    function renderGuideCategories(){
      const wrap=$('guideCats');
      wrap.innerHTML=guideCategories.map(cat=>`<button type="button" class="cat-pill${cat===activeGuideCategory?' active':''}" data-cat="${escapeHtml(cat)}">${escapeHtml(cat)}</button>`).join('');
      wrap.querySelectorAll('.cat-pill').forEach(btn=>btn.addEventListener('click',()=>{
        activeGuideCategory=btn.dataset.cat;
        renderGuideCategories();
        renderGuideList();
        haptic(6);
      }));
    }
    function renderGuideList(){
      const list=$('guideList');
      if(!guideData?.signs){
        list.innerHTML='<div class="empty-list">Loading sign guide…</div>';
        return;
      }
      const q=$('guideSearch').value.trim().toLowerCase();
      $('guideSearchClear').hidden=!q;
      const entries=Object.entries(guideData.signs)
        .filter(([k,s])=>{
          if(activeGuideCategory!=='All'&&s.category!==activeGuideCategory) return false;
          if(!q) return true;
          return (s.display||'').toLowerCase().includes(q) || k.includes(q) || (s.category||'').toLowerCase().includes(q);
        })
        .sort((a,b)=>(a[1].display||a[0]).localeCompare(b[1].display||b[0]));

      $('guideVisibleCount').textContent=String(entries.length);
      $('guideFilterStatus').textContent=q?`Search: "${q}"`:(activeGuideCategory==='All'?'All signs':activeGuideCategory);
      if(!entries.length){
        list.innerHTML='<div class="empty-list">No signs match that search. Try clearing the filter.</div>';
        return;
      }
      list.innerHTML=entries.map(([k,s])=>{
        const hShort=s.handedness==='Both hands'?'2H':'1H';
        return `<button type="button" class="sign-chip${k===activeGuideKey?' active':''}" data-sign="${escapeHtml(k)}"><span>${escapeHtml(s.display||k)}</span><span class="chip-h">${hShort}</span></button>`;
      }).join('');
      list.querySelectorAll('.sign-chip').forEach(btn=>btn.addEventListener('click',()=>{
        selectGuideSign(btn.dataset.sign);
        haptic(6);
      }));
    }
    function selectGuideSign(key){
      const sign=guideData?.signs?.[key];
      if(!sign) return;
      activeGuideKey=key;
      guideProgress=0;
      guideLoopPauseUntil=0;
      $('guideScrub').value='0';
      $('guideTimeLabel').textContent='0%';
      $('guideWordTitle').textContent=sign.display||key;
      $('guideCategory').textContent=sign.category||'ISL';
      $('guideHandBadge').textContent=sign.handedness||'Hand sign';
      const steps=sign.steps||[];
      $('guideStepText0').textContent=steps[0]||'Position your hand cleanly in view.';
      $('guideStepText1').textContent=steps[1]||'Follow the animated motion path.';
      $('guideStepText2').textContent=steps[2]||'Hold the final pose briefly (~0.4s) to lock.';
      $('guideTip').textContent=sign.handedness==='Both hands'
        ?'Tip: Keep both hands visible inside the frame and hold the end pose briefly (~0.4s).'
        :`Tip: ${sign.handshape?`Handshape: ${sign.handshape}. `:''}Hold the end pose briefly (~0.4s) for clean recognition.`;
      $('guideList').querySelectorAll('.sign-chip').forEach(el=>el.classList.toggle('active',el.dataset.sign===key));
      drawGuideFrame(sign,0);
      if(!sign.frames) loadGuideFrames(key).then(()=>{ if(activeGuideKey===key) drawGuideFrame(sign,guideProgress); });
      if($('guideModal').classList.contains('show')&&guidePlaying) startGuideAnimation();
    }
    // Each sign's keyframes live in lib/signs/<word>.json and load when the sign is first opened.
    const guideFrameLoads=new Map();
    function loadGuideFrames(key){
      const sign=guideData?.signs?.[key];
      if(!sign||sign.frames) return Promise.resolve();
      if(!guideFrameLoads.has(key)){
        sign.framesFailed=false;
        guideFrameLoads.set(key,fetch(`./lib/signs/${encodeURIComponent(key)}.json`)
          .then(r=>r.ok?r.json():Promise.reject(new Error(`HTTP ${r.status}`)))
          .then(d=>{ sign.frames=d.frames; })
          .catch(e=>{ sign.framesFailed=true; guideFrameLoads.delete(key); console.warn('Sign guide animation failed to load',key,e); }));
      }
      return guideFrameLoads.get(key);
    }
    // Catmull-Rom through the keyframes: smooth, human-paced motion instead of straight jumps between poses.
    function guideTrack(frames,slot,fPos){
      const n=frames.length, i1=Math.floor(fPos), t=fPos-i1;
      const at=(i)=>frames[Math.max(0,Math.min(n-1,i))][slot];
      const p1=at(i1), p2=at(i1+1);
      if(!p1||!p2) return t<0.5?(p1||p2):(p2||p1);
      const p0=at(i1-1)||p1, p3=at(i1+2)||p2;
      const t2=t*t, t3=t2*t, out=new Array(p1.length);
      for(let k=0;k<p1.length;k++){
        out[k]=0.5*(2*p1[k]+(p2[k]-p0[k])*t+(2*p0[k]-5*p1[k]+4*p2[k]-p3[k])*t2+(3*p1[k]-p0[k]-3*p2[k]+p3[k])*t3);
      }
      return out;
    }
    const GUIDE_SKIN='#e2b294', GUIDE_SKIN_EDGE='#9a6248', GUIDE_SHIRT='#475f7b', GUIDE_SHIRT_EDGE='#26364a', GUIDE_HAIR='#2b211c';
    const GUIDE_HAND_EDGE={r:'#047857',l:'#1d4ed8'};
    const GUIDE_FINGERS=[[17,18,19,20],[13,14,15,16],[9,10,11,12],[5,6,7,8],[1,2,3,4]];
    // Two-bone IK: tracked pose elbows lag or jump when hands are near the face, so the elbow is placed
    // from shoulder and wrist with human arm lengths. Elbows hang down when signing; the tracked elbow
    // only breaks a near tie.
    function guideElbow(sh,wr,hint,U,F){
      const dx=wr[0]-sh[0], dy=wr[1]-sh[1], d=Math.hypot(dx,dy)||1;
      const r=Math.max(Math.abs(U-F)+1,Math.min(d,U+F-1));
      const a=(U*U-F*F+r*r)/(2*r), h=Math.sqrt(Math.max(0,U*U-a*a));
      const ux=dx/d, uy=dy/d, bx=sh[0]+ux*a, by=sh[1]+uy*a;
      const c1=[bx-uy*h,by+ux*h], c2=[bx+uy*h,by-ux*h];
      if(Math.abs(c1[1]-c2[1])>0.15*U) return c1[1]>c2[1]?c1:c2;
      const dist=(p)=>Math.hypot(p[0]-hint[0],p[1]-hint[1]);
      return dist(c1)<=dist(c2)?c1:c2;
    }
    // A limb as a rounded capsule with a darker outline.
    function guideLimb(ctx,a,b,width,fill,edge){
      ctx.lineCap='round';
      ctx.beginPath(); ctx.moveTo(a[0],a[1]); ctx.lineTo(b[0],b[1]);
      ctx.strokeStyle=edge; ctx.lineWidth=width+3; ctx.stroke();
      ctx.strokeStyle=fill; ctx.lineWidth=width; ctx.stroke();
    }
    // Filled palm and tapered fingers so the handshape reads like a real hand. P(i) gives canvas [x,y].
    function drawGuideHand(ctx,P,edge){
      const w=P(0), m=P(9);
      const palm=Math.hypot(m[0]-w[0],m[1]-w[1]);
      const fw=Math.max(3,palm*0.27);
      ctx.lineJoin='round'; ctx.lineCap='round';
      ctx.beginPath();
      [0,1,5,9,13,17].forEach((i,k)=>{ const p=P(i); k?ctx.lineTo(p[0],p[1]):ctx.moveTo(p[0],p[1]); });
      ctx.closePath();
      ctx.strokeStyle=edge; ctx.lineWidth=fw+3; ctx.stroke();
      ctx.strokeStyle=GUIDE_SKIN; ctx.lineWidth=fw; ctx.stroke();
      ctx.fillStyle=GUIDE_SKIN; ctx.fill();
      for(const f of GUIDE_FINGERS){
        // outline pass, then fill pass, so neighbouring fingers stay visually separate
        for(const pass of [0,1]){
          for(let k=0;k<f.length-1;k++){
            const a=P(f[k]), b=P(f[k+1]), width=fw*(1-0.12*k);
            ctx.beginPath(); ctx.moveTo(a[0],a[1]); ctx.lineTo(b[0],b[1]);
            ctx.strokeStyle=pass?GUIDE_SKIN:edge; ctx.lineWidth=pass?width:width+3; ctx.stroke();
          }
        }
        const tip=P(f[f.length-1]);
        ctx.beginPath(); ctx.arc(tip[0],tip[1],Math.max(1.2,fw*0.22),0,Math.PI*2);
        ctx.fillStyle='rgba(255,236,226,0.85)'; ctx.fill();
      }
    }
    function drawGuideFrame(sign,tNorm){
      const canvas=$('guideCanvas');
      if(!canvas||!sign) return;
      const ctx=canvas.getContext('2d');
      const dpr=Math.min(2,window.devicePixelRatio||1);
      const cw=canvas.clientWidth||380, ch=canvas.clientHeight||380;
      if(canvas.width!==Math.round(cw*dpr)||canvas.height!==Math.round(ch*dpr)){
        canvas.width=Math.round(cw*dpr); canvas.height=Math.round(ch*dpr);
      }
      ctx.setTransform(dpr,0,0,dpr,0,0);
      ctx.clearRect(0,0,cw,ch);
      if(!sign.frames?.length){
        ctx.fillStyle='#07090d'; ctx.fillRect(0,0,cw,ch);
        ctx.fillStyle='rgba(228,228,231,0.75)'; ctx.font='600 13px system-ui,sans-serif'; ctx.textAlign='center';
        ctx.fillText(sign.framesFailed?'Animation unavailable. Check your connection.':'Loading animation…',cw/2,ch/2);
        return;
      }

      const frames=sign.frames;
      const fPos=Math.max(0,Math.min(frames.length-1,tNorm*(frames.length-1)));
      const i0=Math.floor(fPos);
      const pose=guideTrack(frames,'p',fPos);
      const hands={l:guideTrack(frames,'l',fPos),r:guideTrack(frames,'r',fPos)};

      // View: x 0-1000, y 40-1120 (above the head to hands resting at the lap) fitted into the canvas.
      const scale=Math.min(cw/1000,ch/1080);
      const ox=(cw-1000*scale)/2, oy=(ch-1080*scale)/2-40*scale;
      const tx=(v)=>ox+(guideMirror?1000-v:v)*scale;
      const ty=(v)=>oy+v*scale;
      const pt=(arr,i)=>[tx(arr[i*2]),ty(arr[i*2+1])];

      const bg=ctx.createRadialGradient(cw/2,ch*0.42,10,cw/2,ch*0.42,Math.max(cw,ch)*0.75);
      bg.addColorStop(0,'#1b2330'); bg.addColorStop(1,'#07090d');
      ctx.fillStyle=bg; ctx.fillRect(0,0,cw,ch);

      if(pose){
        const nose=pt(pose,0), mouth=pt(pose,1), lsh=pt(pose,2), rsh=pt(pose,3);
        const lel=pt(pose,4), rel=pt(pose,5);
        const shW=Math.max(30,Math.hypot(rsh[0]-lsh[0],rsh[1]-lsh[1]));
        const mid=[(lsh[0]+rsh[0])/2,(lsh[1]+rsh[1])/2];
        // Perpendicular to the shoulder line, pointing down the body.
        let ux=(rsh[0]-lsh[0])/shW, uy=(rsh[1]-lsh[1])/shW, dx=-uy, dy=ux;
        if(dy<0){ dx=-dx; dy=-dy; }
        const along=(p,s,d)=>[p[0]+ux*s+dx*d,p[1]+uy*s+dy*d];
        const lsign=Math.sign((lsh[0]-mid[0])*ux+(lsh[1]-mid[1])*uy)||-1;
        // Hips are not tracked well on seated signers: the waist follows the shoulders.
        const lhip=along(lsh,-lsign*0.1*shW,1.55*shW), rhip=along(rsh,lsign*0.1*shW,1.55*shW);
        const eyes=pose.length>=20?[pt(pose,8),pt(pose,9)]:null;
        const eyeMid=eyes?[(eyes[0][0]+eyes[1][0])/2,(eyes[0][1]+eyes[1][1])/2]:[nose[0],nose[1]-0.08*shW];
        const head=[eyeMid[0]*0.6+mouth[0]*0.4,eyeMid[1]*0.6+mouth[1]*0.4-0.06*shW];
        const rx=0.27*shW, ry=0.35*shW;
        const tilt=eyes?Math.atan2(eyes[1][1]-eyes[0][1],eyes[1][0]-eyes[0][0]):0;
        const headTilt=Math.abs(tilt)>Math.PI/2?tilt-Math.sign(tilt)*Math.PI:tilt;

        // Neck, then torso over it.
        guideLimb(ctx,along(mid,0,-0.05*shW),[head[0],head[1]+ry*0.6],0.2*shW,GUIDE_SKIN,GUIDE_SKIN_EDGE);
        const shirt=ctx.createLinearGradient(mid[0],mid[1],mid[0],mid[1]+1.6*shW);
        shirt.addColorStop(0,GUIDE_SHIRT); shirt.addColorStop(1,GUIDE_SHIRT_EDGE);
        const lo=along(lsh,lsign*0.1*shW,0.04*shW), ro=along(rsh,-lsign*0.1*shW,0.04*shW);
        const neckBase=along(mid,0,-0.12*shW), hipMid=along(mid,0,1.62*shW);
        ctx.beginPath();
        ctx.moveTo(lo[0],lo[1]);
        ctx.quadraticCurveTo(neckBase[0],neckBase[1],ro[0],ro[1]);
        ctx.quadraticCurveTo(...along(ro,0,0.8*shW),rhip[0],rhip[1]);
        ctx.quadraticCurveTo(hipMid[0],hipMid[1],lhip[0],lhip[1]);
        ctx.quadraticCurveTo(...along(lo,0,0.8*shW),lo[0],lo[1]);
        ctx.closePath();
        ctx.fillStyle=shirt; ctx.fill();
        ctx.strokeStyle=GUIDE_SHIRT_EDGE; ctx.lineWidth=2; ctx.stroke();
        // Collar
        ctx.beginPath(); ctx.ellipse(mid[0],mid[1]-0.04*shW,0.13*shW,0.07*shW,headTilt,0,Math.PI);
        ctx.fillStyle=GUIDE_SKIN; ctx.fill();

        // Head: ears, face, hair, eyes and mouth so the facing direction is clear.
        ctx.save();
        ctx.translate(head[0],head[1]); ctx.rotate(headTilt);
        for(const s of [-1,1]){
          ctx.beginPath(); ctx.ellipse(s*rx*0.98,ry*0.05,rx*0.16,ry*0.22,0,0,Math.PI*2);
          ctx.fillStyle=GUIDE_SKIN; ctx.fill(); ctx.strokeStyle=GUIDE_SKIN_EDGE; ctx.lineWidth=1.5; ctx.stroke();
        }
        ctx.beginPath(); ctx.ellipse(0,0,rx,ry,0,0,Math.PI*2);
        ctx.fillStyle=GUIDE_SKIN; ctx.fill();
        ctx.save(); ctx.clip();
        ctx.fillStyle=GUIDE_HAIR; ctx.beginPath(); ctx.ellipse(0,-ry*0.55,rx*1.1,ry*0.62,0,0,Math.PI*2); ctx.fill();
        ctx.restore();
        ctx.beginPath(); ctx.ellipse(0,0,rx,ry,0,0,Math.PI*2);
        ctx.strokeStyle=GUIDE_SKIN_EDGE; ctx.lineWidth=2; ctx.stroke();
        ctx.restore();
        ctx.fillStyle='#1f1612';
        const eyeR=Math.max(1.5,0.03*shW);
        for(const e of (eyes||[[eyeMid[0]-0.09*shW,eyeMid[1]],[eyeMid[0]+0.09*shW,eyeMid[1]]])){ ctx.beginPath(); ctx.arc(e[0],e[1],eyeR,0,Math.PI*2); ctx.fill(); }
        ctx.strokeStyle='#8c4a3c'; ctx.lineWidth=Math.max(1.5,0.022*shW); ctx.lineCap='round';
        ctx.beginPath(); ctx.moveTo(mouth[0]-0.07*shW,mouth[1]); ctx.quadraticCurveTo(mouth[0],mouth[1]+0.035*shW,mouth[0]+0.07*shW,mouth[1]); ctx.stroke();

        // Motion trail of each hand's wrist up to now.
        for(const [slot,rgb] of [['l','96,165,250'],['r','16,185,129']]){
          const pts=[];
          for(let k=0;k<=i0;k++){ const h=frames[k][slot]; if(h) pts.push([tx(h[0]),ty(h[1])]); }
          if(hands[slot]) pts.push([tx(hands[slot][0]),ty(hands[slot][1])]);
          for(let k=1;k<pts.length;k++){
            ctx.strokeStyle=`rgba(${rgb},${(0.1+0.45*(k/pts.length)).toFixed(2)})`;
            ctx.lineWidth=2+2*(k/pts.length);
            ctx.beginPath(); ctx.moveTo(pts[k-1][0],pts[k-1][1]); ctx.lineTo(pts[k][0],pts[k][1]); ctx.stroke();
          }
        }

        // Arms: sleeve, forearm to the tracked hand's wrist (or the pose wrist), then the hand.
        for(const [slot,sh,elHint,wi] of [['l',lsh,lel,6],['r',rsh,rel,7]]){
          const h=hands[slot];
          const wrist=h?[tx(h[0]),ty(h[1])]:pt(pose,wi);
          const el=guideElbow(sh,wrist,elHint,0.8*shW,0.72*shW);
          guideLimb(ctx,sh,el,0.2*shW,GUIDE_SHIRT,GUIDE_SHIRT_EDGE);
          guideLimb(ctx,el,wrist,0.13*shW,GUIDE_SKIN,GUIDE_SKIN_EDGE);
          if(h){
            drawGuideHand(ctx,(i)=>[tx(h[i*2]),ty(h[i*2+1])],GUIDE_HAND_EDGE[slot]);
          }else{
            // Untracked hand (usually resting): a relaxed hand along the forearm.
            const fx=wrist[0]-el[0], fy=wrist[1]-el[1], fl=Math.hypot(fx,fy)||1;
            const c=[wrist[0]+fx/fl*0.1*shW,wrist[1]+fy/fl*0.1*shW];
            ctx.beginPath(); ctx.ellipse(c[0],c[1],0.12*shW,0.08*shW,Math.atan2(fy,fx),0,Math.PI*2);
            ctx.fillStyle=GUIDE_SKIN; ctx.fill(); ctx.strokeStyle=GUIDE_HAND_EDGE[slot]; ctx.lineWidth=2; ctx.stroke();
          }
        }
      }

      // Handshape close-up of the leading hand, in the top corner away from it so it never covers the hand.
      const lead=sign.handedness==='Left hand'?(hands.l?'l':'r'):(hands.r?'r':'l');
      const lh=hands[lead];
      if(lh){
        // Side fixed per sign (mean lead-wrist position), so the close-up does not flip mid-animation.
        let sx=0, sn=0;
        for(const f of frames){ const h=f[lead]; if(h){ sx+=tx(h[0]); sn++; } }
        const box=Math.round(Math.min(cw,ch)*0.3), onRight=(sn?sx/sn:tx(lh[0]))<cw/2;
        const bx=onRight?cw-box-10:10, by=onRight?10:36;
        ctx.fillStyle='rgba(9,11,15,0.72)'; ctx.strokeStyle='rgba(255,255,255,0.14)'; ctx.lineWidth=1;
        ctx.beginPath(); ctx.roundRect?ctx.roundRect(bx,by,box,box,10):ctx.rect(bx,by,box,box); ctx.fill(); ctx.stroke();
        let x0=Infinity,y0=Infinity,x1=-Infinity,y1=-Infinity;
        for(let i=0;i<21;i++){ const x=tx(lh[i*2]), y=ty(lh[i*2+1]); x0=Math.min(x0,x); x1=Math.max(x1,x); y0=Math.min(y0,y); y1=Math.max(y1,y); }
        const pad=box*0.16, s=Math.min((box-2*pad)/Math.max(1,x1-x0),(box-2*pad-10)/Math.max(1,y1-y0));
        const cx=bx+box/2-(x0+x1)/2*s, cy=by+box/2+6-(y0+y1)/2*s;
        drawGuideHand(ctx,(i)=>[cx+tx(lh[i*2])*s,cy+ty(lh[i*2+1])*s],GUIDE_HAND_EDGE[lead]);
        ctx.fillStyle='rgba(228,228,231,0.85)'; ctx.font='600 10px system-ui,sans-serif'; ctx.textAlign='left';
        ctx.fillText('Handshape',bx+8,by+15);
      }

      // Progress track bar along bottom edge
      ctx.fillStyle='rgba(255,255,255,0.12)';
      ctx.fillRect(10,ch-6,cw-20,3);
      ctx.fillStyle='#10b981';
      ctx.fillRect(10,ch-6,(cw-20)*tNorm,3);

      // Sync phase pill & 3-step highlight
      const stepIdx=tNorm<0.33?0:(tNorm<0.75?1:2);
      $('guidePhasePill').textContent=stepIdx===0?'1 · Prepare':(stepIdx===1?'2 · Sign motion':'3 · Hold pose');
      for(let s=0;s<3;s++) $(`guideStep${s}`).classList.toggle('active',s===stepIdx);
    }
    function setGuidePlayIcon(){
      $('guidePlayIcon').innerHTML=guidePlaying
        ?'<rect x="6" y="5" width="4" height="14" rx="1"/><rect x="14" y="5" width="4" height="14" rx="1"/>'
        :'<polygon points="7 5 19 12 7 19 7 5"/>';
      $('guidePlayBtn').setAttribute('aria-label',guidePlaying?'Pause animation':'Play animation');
    }
    function stopGuideAnimation(){
      if(guideRaf!==null){ cancelAnimationFrame(guideRaf); guideRaf=null; }
    }
    function startGuideAnimation(){
      stopGuideAnimation();
      if(!guidePlaying){
        const sign=guideData?.signs?.[activeGuideKey];
        if(sign) drawGuideFrame(sign,guideProgress);
        return;
      }
      const reduceMotion=window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
      let lastStepDraw=0;
      guideLastTick=performance.now();
      const tick=(now)=>{
        if(!$('guideModal').classList.contains('show')||!guidePlaying){ guideRaf=null; return; }
        const sign=guideData?.signs?.[activeGuideKey];
        const dt=Math.min(64,now-guideLastTick);
        guideLastTick=now;
        if(sign){
          if(guideLoopPauseUntil>0){
            if(now>=guideLoopPauseUntil){
              guideLoopPauseUntil=0;
              guideProgress=0;
            }
          }else{
            const dur=(sign.durationMs||2000)/guideSpeed;
            guideProgress+=dt/dur;
            if(guideProgress>=1){
              guideProgress=1;
              guideLoopPauseUntil=now+480;
            }
          }
          if(!reduceMotion || now-lastStepDraw>=320 || guideProgress===0 || guideProgress===1){
            lastStepDraw=now;
            $('guideScrub').value=String(Math.round(guideProgress*100));
            $('guideTimeLabel').textContent=`${Math.round(guideProgress*100)}%`;
            drawGuideFrame(sign,guideProgress);
          }
        }
        guideRaf=requestAnimationFrame(tick);
      };
      guideRaf=requestAnimationFrame(tick);
    }
    function openSignGuide(){
      openModal($('guideModal'));
      if(guideData?.signs){
        if(!activeGuideKey){
          const keys=Object.keys(guideData.signs);
          if(keys.length) selectGuideSign(guideData.signs.hello?'hello':keys.sort()[0]);
        }else{
          drawGuideFrame(guideData.signs[activeGuideKey],guideProgress);
        }
        setGuidePlayIcon();
        if(guidePlaying) startGuideAnimation();
      }
    }
    $('guideOpen').addEventListener('click',()=>{ openSignGuide(); haptic(6); });
    $('guideClose').addEventListener('click',()=>closeModal($('guideModal')));
    $('guideSearch').addEventListener('input',renderGuideList);
    $('guideSearchClear').addEventListener('click',()=>{ $('guideSearch').value=''; renderGuideList(); $('guideSearch').focus(); });
    $('guidePlayBtn').addEventListener('click',()=>{
      guidePlaying=!guidePlaying;
      if(guidePlaying && guideProgress>=0.99){ guideProgress=0; guideLoopPauseUntil=0; }
      setGuidePlayIcon();
      if(guidePlaying) startGuideAnimation();
      else stopGuideAnimation();
      haptic(6);
    });
    $('guideScrub').addEventListener('input',e=>{
      guidePlaying=false;
      setGuidePlayIcon();
      stopGuideAnimation();
      guideLoopPauseUntil=0;
      guideProgress=Number(e.target.value)/100;
      $('guideTimeLabel').textContent=`${Math.round(guideProgress*100)}%`;
      const sign=guideData?.signs?.[activeGuideKey];
      if(sign) drawGuideFrame(sign,guideProgress);
    });
    document.querySelectorAll('#guideModal .speed-btn').forEach(btn=>btn.addEventListener('click',()=>{
      guideSpeed=Number(btn.dataset.speed)||0.65;
      document.querySelectorAll('#guideModal .speed-btn').forEach(b=>b.classList.toggle('active',b===btn));
      haptic(6);
    }));
    $('guideMirrorBtn').addEventListener('click',()=>{
      guideMirror=!guideMirror;
      $('guideMirrorBtn').classList.toggle('is-active',guideMirror);
      const sign=guideData?.signs?.[activeGuideKey];
      if(sign) drawGuideFrame(sign,guideProgress);
      haptic(6);
    });
    $('guideSpeakBtn').addEventListener('click',()=>{
      const sign=guideData?.signs?.[activeGuideKey];
      if(sign) speak(sign.display||activeGuideKey);
      haptic(8);
    });

    // Theme Mode Controller
    const savedTheme=localStorage.getItem('signbridge.theme');
    function applyTheme(dark){
      document.body.classList.toggle('dark',dark); document.documentElement.dataset.theme=dark?'dark':'light';
      localStorage.setItem('signbridge.theme',dark?'dark':'light');
      document.querySelector('meta[name="theme-color"]').content=dark?'#050507':'#f6f7f9';
      $('themeLightBtn').classList.toggle('active',!dark);
      $('themeDarkBtn').classList.toggle('active',dark);
    }
    applyTheme(savedTheme==='dark');
    $('themeLightBtn').addEventListener('click',()=>{ applyTheme(false); haptic(6); });
    $('themeDarkBtn').addEventListener('click',()=>{ applyTheme(true); haptic(6); });

    (async()=>{
      // Hand tracking gets the bandwidth first; the sign model, then the offline cache, follow it.
      loadGuideIndex();
      initHands().finally(()=>initTrainedAssets().finally(registerServiceWorker));
      if(navigator.mediaDevices?.getUserMedia)startCamera();else showCameraError('Camera not supported','Open this page in a modern browser using HTTPS or localhost.');
      samples=await loadSamples();
      renderSamples();renderSentence();applySettings();syncProfileUi();
      await refreshCloudSamples();
      const sessionUser=await checkSession();
      if(sessionUser){
        isAuthenticated=true; currentUser=sessionUser;
        setRole(sessionUser.role==='Admin'?'Admin':'User');
        if(sessionUser.role==='Admin') $('syncLocalBtn').classList.add('show');
      }
    })();
    function registerServiceWorker(){
      if('serviceWorker'in navigator && location.protocol.startsWith('http')) navigator.serviceWorker.register('./sw.js').catch(()=>{});
    }
    window.addEventListener('beforeunload',()=>{if(cameraStream)cameraStream.getTracks().forEach(t=>t.stop());try{recognition?.stop();}catch{}});
