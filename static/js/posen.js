// Pose Detection Configuration
const minConfidence = 0.3;
const legConfidence = 0.25;
const stickFigureColor = "#34d399";
let isRunning = false;
let webcam = null;
let net = null;
let webcamContainer = null;
let isRecording = false;

// DOM Elements
const video = document.getElementById("webcam");
const canvas = document.getElementById("output");
const ctx = canvas.getContext("2d");
const startButton = document.getElementById("start-button");
const recordButton = document.getElementById("record-button");
const captureButton = document.getElementById("capture-button");
const statusDiv = document.getElementById("status");
let previousPoses = []; // Store previous poses for smoothing
// Lightweight tracking to smooth across frames and handle occlusion
let poseTracks = [];
let nextTrackId = 1;
const TRACK_PERSIST_MS = 1200; // how long to keep tracks without updates
const MATCH_DISTANCE = 80; // pixels - max distance to match pose to track (reduced)
const TRACK_SMOOTH = 0.75; // how much to keep old track vs new detection (slightly smoother)
const STATIONARY_THRESHOLD = 6.0; // avg pixel movement below which we consider person standing still (higher = less shake)
let partialVisible = false; // flag set by classifyPose when keypoints are partially visible
const SCALE_FACTOR = 0.7; // Scale down the figure
const SMOOTHING_FACTOR = 0.99; // Increased for ultra-smooth movements (reduce small jitter)
const JOINT_SIZE = 3; // Size of joint circles
const OCCLUSION_OVERLAP = 0.45; // overlap ratio to consider occlusion
const MIN_TRACK_SCORE = 0.12; // minimum keypoint score to include in tracks
const DETECTION_INTERVAL_MS = 80; // throttle pose estimation to ~12.5 FPS

// Person detection settings (simplified)
const MIN_POSE_CONFIDENCE = 0.35; // Minimum overall pose confidence

// Pose classification thresholds and states (in German)
const POSE_STATES = {
  NO_PERSON: "Warte auf Person...",
  PERSON_DETECTED: "Person erkannt!",
  HANDS_UP: "Hände hoch! 🙌",
  T_POSE: "T-Pose! 🦅",
  ARMS_WIDE: "Arme weit offen! 🌟",
  STANDING: "Stehend 🧍",
  WAVE: "Winken! 👋",
  CLAP: "Klatschen! 👏",
  MULTIPLE: "Mehrere Personen erkannt! 👥",
  WAITING: "",
};

// Track when multiple people are detected to lock the pose state
let isMultiplePeopleMode = false;
let isPersonDetected = false;

// Track pose duration
let poseDuration = 0;
let lastPoseUpdateTime = Date.now();

let lastStateChangeTime = Date.now(); // For tracking state duration
const STATE_CHANGE_DELAY = 500; // Minimum time (ms) before state can change

// Canvas setup
function updateCanvasSize() {
  const container = document.getElementById("webcam-container");
  const containerWidth = container.clientWidth;

  // Maintain 4:3 aspect ratio while fitting within container
  const aspectRatio = 4 / 3;
  const width = Math.min(640, containerWidth);
  const height = width / aspectRatio;

  // Update canvas display size
  canvas.style.width = width + "px";
  canvas.style.height = height + "px";

  // Keep drawing dimensions consistent
  canvas.width = 640; // Fixed drawing width
  canvas.height = 480; // Fixed drawing height
}

// Handle window resizing
window.addEventListener("resize", updateCanvasSize);

// Start/Reset button handler
startButton.addEventListener("click", async function () {
  if (isRunning) {
    resetApp();
  } else {
    await requestCamera();
    isRunning = true;
    startButton.textContent = "Stop";
  }
});

// Record button handler
if (recordButton) {
  recordButton.addEventListener("click", function () {
    if (!isRecording) {
      startRecording();
      recordButton.textContent = "Stop Recording";
      recordButton.classList.add("recording");
    } else {
      stopRecording();
      recordButton.textContent = "Start Recording";
      recordButton.classList.remove("recording");
    }
    isRecording = !isRecording;
  });
}

// Capture button handler
if (captureButton) {
  captureButton.addEventListener("click", function () {
    captureFrame();
  });
}

// Capture frame function
function captureFrame() {
  const captureCanvas = document.createElement("canvas");
  captureCanvas.width = video.videoWidth;
  captureCanvas.height = video.videoHeight;
  const captureCtx = captureCanvas.getContext("2d");

  // Draw video frame to canvas
  captureCtx.drawImage(video, 0, 0);

  // Create download link
  const link = document.createElement("a");
  link.download = `pose-capture-${new Date().toISOString()}.png`;
  link.href = captureCanvas.toDataURL();
  link.click();
}

// Record functionality
let mediaRecorder = null;
let recordedChunks = [];

function startRecording() {
  recordedChunks = [];
  const stream = canvas.captureStream(30); // 30 FPS
  mediaRecorder = new MediaRecorder(stream, {
    mimeType: "video/webm;codecs=vp9",
  });

  mediaRecorder.ondataavailable = function (e) {
    if (e.data.size > 0) {
      recordedChunks.push(e.data);
    }
  };

  mediaRecorder.onstop = function () {
    const blob = new Blob(recordedChunks, {
      type: "video/webm",
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `pose-recording-${new Date().toISOString()}.webm`;
    link.click();
    URL.revokeObjectURL(url);
  };

  mediaRecorder.start();
}

function stopRecording() {
  if (mediaRecorder && mediaRecorder.state === "recording") {
    mediaRecorder.stop();
  }
}

// Pose keypoints connections for stick figure
const connections = [
  ["leftShoulder", "rightShoulder"],
  ["leftShoulder", "leftElbow"],
  ["leftElbow", "leftWrist"],
  ["rightShoulder", "rightElbow"],
  ["rightElbow", "rightWrist"],
  ["leftShoulder", "leftHip"],
  ["rightShoulder", "rightHip"],
  ["leftHip", "rightHip"],
  ["leftHip", "leftKnee"],
  ["leftKnee", "leftAnkle"],
  ["rightHip", "rightKnee"],
  ["rightKnee", "rightAnkle"],
]; // Initialize webcam
async function setupCamera() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: {
        width: 640,
        height: 480,
        facingMode: "user",
      },
      audio: false,
    });
    video.srcObject = stream;

    return new Promise((resolve) => {
      video.onloadedmetadata = () => {
        video.width = 640;
        video.height = 480;
        resolve(video);
      };
    });
  } catch (error) {
    console.error("Fehler beim Zugriff auf die Kamera:", error);
    throw error;
  }
}

// Enhanced smooth position with acceleration dampening
function smoothPosition(current, previous) {
  if (!previous) return current;

  // Calculate velocity
  const vx = (current.x - previous.x) * SMOOTHING_FACTOR;
  const vy = (current.y - previous.y) * SMOOTHING_FACTOR;

  // Apply smoothing with velocity dampening
  return {
    x: previous.x + vx * (Math.abs(vx) < 2 ? 1 : 0.8), // Dampen fast movements
    y: previous.y + vy * (Math.abs(vy) < 2 ? 1 : 0.8), // Dampen fast movements
  };
}

// Classify pose based on keypoints
function classifyPose(keypoints) {
  // Check if we have multiple people
  const visibleTracks = poseTracks.filter((t) => !t.hidden).length;
  if (visibleTracks >= 2) {
    if (!isMultiplePeopleMode) {
      isMultiplePeopleMode = true;
      lastPoseState = POSE_STATES.MULTIPLE;
    }
    return POSE_STATES.MULTIPLE;
  } else if (isMultiplePeopleMode && visibleTracks < 2) {
    isMultiplePeopleMode = false;
  }

  if (isMultiplePeopleMode) {
    return lastPoseState;
  }

  const get = (name) => keypoints.find((k) => k.part === name);
  const score = (name) => {
    const p = get(name);
    return p ? p.score || 0 : 0;
  };

  // Quick helpers for keypoint lookup
  const leftShoulder = get("leftShoulder");
  const rightShoulder = get("rightShoulder");
  const leftElbow = get("leftElbow");
  const rightElbow = get("rightElbow");
  const leftWrist = get("leftWrist");
  const rightWrist = get("rightWrist");

  const shoulderY = (leftShoulder.position.y + rightShoulder.position.y) / 2;
  const shoulderX = Math.abs(
    leftShoulder.position.x - rightShoulder.position.x
  );

  // Check if wrists are above shoulders (hands up)
  const handsUp =
    leftWrist && rightWrist
      ? (leftWrist.position.y < shoulderY - 30 &&
          score("leftWrist") > minConfidence) ||
        (rightWrist.position.y < shoulderY - 30 &&
          score("rightWrist") > minConfidence)
      : false;

  // Check for T-pose
  const tPose =
    leftWrist && rightWrist && leftElbow && rightElbow
      ? Math.abs(leftWrist.position.y - shoulderY) < 30 &&
        Math.abs(rightWrist.position.y - shoulderY) < 30 &&
        leftWrist.position.x < leftShoulder.position.x - shoulderX / 2 &&
        rightWrist.position.x > rightShoulder.position.x + shoulderX / 2 &&
        score("leftWrist") > minConfidence &&
        score("rightWrist") > minConfidence
      : false;

  // Check for arms wide open
  const armsWide =
    leftWrist && rightWrist && leftElbow && rightElbow
      ? leftWrist.position.x < leftElbow.position.x &&
        rightWrist.position.x > rightElbow.position.x &&
        Math.abs(leftWrist.position.y - shoulderY) < 50 &&
        Math.abs(rightWrist.position.y - shoulderY) < 50 &&
        score("leftWrist") > minConfidence &&
        score("rightWrist") > minConfidence
      : false;

  // Check for boxing pose
  const isBoxing =
    leftWrist && rightWrist && leftElbow && rightElbow
      ? Math.abs(leftWrist.position.y - shoulderY) < 40 &&
        Math.abs(rightWrist.position.y - shoulderY) < 40 &&
        leftWrist.position.x > leftShoulder.position.x - shoulderX / 2 &&
        rightWrist.position.x < rightShoulder.position.x + shoulderX / 2 &&
        Math.abs(leftElbow.position.y - shoulderY) < 30 &&
        Math.abs(rightElbow.position.y - shoulderY) < 30 &&
        score("leftWrist") > minConfidence &&
        score("rightWrist") > minConfidence
      : false;

  // Check for wave
  const isWaving =
    leftWrist && rightWrist
      ? ((leftWrist.position.y < shoulderY - 20 &&
          score("leftWrist") > minConfidence) ||
          (rightWrist.position.y < shoulderY - 20 &&
            score("rightWrist") > minConfidence)) &&
        ((leftWrist.lastX &&
          Math.abs(leftWrist.position.x - leftWrist.lastX) > 15) ||
          (rightWrist.lastX &&
            Math.abs(rightWrist.position.x - rightWrist.lastX) > 15))
      : false;

  // Update wrist positions for wave detection
  if (leftWrist) leftWrist.lastX = leftWrist.position.x;
  if (rightWrist) rightWrist.lastX = rightWrist.position.x;

  // Zusätzliche einfache Posen: Klatschen und Muskel zeigen
  const isClapping =
    leftWrist && rightWrist
      ? score("leftWrist") > minConfidence &&
        score("rightWrist") > minConfidence &&
        Math.hypot(
          leftWrist.position.x - rightWrist.position.x,
          leftWrist.position.y - rightWrist.position.y
        ) < 60 &&
        Math.abs(
          (leftWrist.position.y + rightWrist.position.y) / 2 - shoulderY
        ) < 60
      : false;

  const leftStrong =
    leftWrist && leftElbow && leftShoulder
      ? score("leftWrist") > minConfidence &&
        Math.abs(leftWrist.position.y - leftElbow.position.y) < 40 &&
        leftWrist.position.y < leftShoulder.position.y + 30
      : false;
  const rightStrong =
    rightWrist && rightElbow && rightShoulder
      ? score("rightWrist") > minConfidence &&
        Math.abs(rightWrist.position.y - rightElbow.position.y) < 40 &&
        rightWrist.position.y < rightShoulder.position.y + 30
      : false;
  const isStrong = leftStrong || rightStrong;

  const leftWristMove =
    leftWrist && leftWrist.lastX
      ? Math.abs(leftWrist.position.x - leftWrist.lastX)
      : 0;
  const rightWristMove =
    rightWrist && rightWrist.lastX
      ? Math.abs(rightWrist.position.x - rightWrist.lastX)
      : 0;

  // Determine pose state
  if (handsUp) {
    lastPoseState = POSE_STATES.HANDS_UP;
  } else if (tPose) {
    lastPoseState = POSE_STATES.T_POSE;
  } else if (armsWide) {
    lastPoseState = POSE_STATES.ARMS_WIDE;
  } else if (isWaving) {
    lastPoseState = POSE_STATES.WAVE;
  } else if (isClapping) {
    lastPoseState = POSE_STATES.CLAP;
  } else {
    // Check if any joints are moving significantly
    const anyJoint = [leftWrist, rightWrist, leftElbow, rightElbow].some(
      (j) => j && Math.abs(j.position.y - shoulderY) > 20
    );
    lastPoseState = anyJoint ? POSE_STATES.STANDING : POSE_STATES.WAITING;
  }

  return lastPoseState;
}

// Draw stick figure for a single pose
function drawStickFigure(pose, previousPose) {
  // Merge current keypoints with previous for smoothness
  const keypoints = pose.keypoints.map((kp, index) => {
    const prevKp = previousPose ? previousPose.keypoints[index] : null;
    const smoothedPos = prevKp
      ? smoothPosition(kp.position, prevKp.position)
      : kp.position;
    return { ...kp, position: smoothedPos };
  });

  // Determine a lightweight drawing threshold so seated/smaller people still show
  const DRAW_MIN_SCORE = 0.12;

  // Compute bounding box of visible keypoints to allow dynamic scaling/centering
  const visiblePoints = keypoints.filter((k) => k.score > DRAW_MIN_SCORE);
  let bbox = {
    minX: 0,
    minY: 0,
    maxX: video.videoWidth,
    maxY: video.videoHeight,
  };
  if (visiblePoints.length > 0) {
    bbox.minX = Math.min(...visiblePoints.map((k) => k.position.x));
    bbox.maxX = Math.max(...visiblePoints.map((k) => k.position.x));
    bbox.minY = Math.min(...visiblePoints.map((k) => k.position.y));
    bbox.maxY = Math.max(...visiblePoints.map((k) => k.position.y));
  }

  // Use a stable global base scale (maps video pixels to canvas) so proportions (arm length) match camera
  const baseScaleX = canvas.width / video.videoWidth;
  const baseScaleY = canvas.height / video.videoHeight;
  const baseScale = Math.min(baseScaleX, baseScaleY);
  const finalScale = baseScale * SCALE_FACTOR;
  // Center video on canvas
  const offsetX = (canvas.width - video.videoWidth * finalScale) / 2;
  const offsetY = (canvas.height - video.videoHeight * finalScale) / 2;

  // Improve arm detection: if wrist is missing/low-confidence, infer its position from shoulder->elbow vector
  ["left", "right"].forEach((side) => {
    const shoulder = keypoints.find((k) => k.part === `${side}Shoulder`);
    const elbow = keypoints.find((k) => k.part === `${side}Elbow`);
    const wrist = keypoints.find((k) => k.part === `${side}Wrist`);
    if (
      shoulder &&
      elbow &&
      (!wrist || (wrist.score || 0) < DRAW_MIN_SCORE) &&
      shoulder.score > DRAW_MIN_SCORE &&
      elbow.score > DRAW_MIN_SCORE
    ) {
      // vector from shoulder to elbow
      const vx = elbow.position.x - shoulder.position.x;
      const vy = elbow.position.y - shoulder.position.y;
      const dist = Math.hypot(vx, vy) || 1;
      // extend vector to estimate wrist position (factor 1.15)
      const factor = 1.15;
      const wx = elbow.position.x + (vx / dist) * dist * factor;
      const wy = elbow.position.y + (vy / dist) * dist * factor;
      if (wrist) {
        // gently nudge wrist towards estimated position if low confidence
        wrist.position.x = wrist.position.x * 0.35 + wx * 0.65;
        wrist.position.y = wrist.position.y * 0.35 + wy * 0.65;
        wrist.score = Math.max(wrist.score || 0, DRAW_MIN_SCORE + 0.01);
      } else {
        // create a pseudo-wrist keypoint
        keypoints.push({
          part: `${side}Wrist`,
          position: { x: wx, y: wy },
          score: DRAW_MIN_SCORE + 0.02,
        });
      }
    }
  });

  // Draw torso bounding box for clearer seated/partial views
  const leftShoulder = keypoints.find((k) => k.part === "leftShoulder");
  const rightShoulder = keypoints.find((k) => k.part === "rightShoulder");
  const leftHip = keypoints.find((k) => k.part === "leftHip");
  const rightHip = keypoints.find((k) => k.part === "rightHip");
  if (
    leftShoulder &&
    rightShoulder &&
    leftHip &&
    rightHip &&
    [leftShoulder, rightShoulder, leftHip, rightHip].every(
      (k) => k.score > DRAW_MIN_SCORE
    )
  ) {
    const torsoMinX =
      Math.min(
        leftShoulder.position.x,
        rightShoulder.position.x,
        leftHip.position.x,
        rightHip.position.x
      ) *
        finalScale +
      offsetX;
    const torsoMaxX =
      Math.max(
        leftShoulder.position.x,
        rightShoulder.position.x,
        leftHip.position.x,
        rightHip.position.x
      ) *
        finalScale +
      offsetX;
    const torsoMinY =
      Math.min(
        leftShoulder.position.y,
        rightShoulder.position.y,
        leftHip.position.y,
        rightHip.position.y
      ) *
        finalScale +
      offsetY;
    const torsoMaxY =
      Math.max(
        leftShoulder.position.y,
        rightShoulder.position.y,
        leftHip.position.y,
        rightHip.position.y
      ) *
        finalScale +
      offsetY;
    ctx.strokeStyle = "rgba(0,255,0,0.08)";
    ctx.lineWidth = 2;
    ctx.strokeRect(
      torsoMinX,
      torsoMinY,
      Math.max(4, torsoMaxX - torsoMinX),
      Math.max(4, torsoMaxY - torsoMinY)
    );
  }

  // Draw connections with confidence-based alpha and width so faint limbs are visible
  connections.forEach(([p1, p2]) => {
    const point1 = keypoints.find((kp) => kp.part === p1);
    const point2 = keypoints.find((kp) => kp.part === p2);
    if (!point1 || !point2) return;

    const avgScore = (point1.score + point2.score) / 2;
    // draw if either is reasonably visible
    if (
      avgScore > DRAW_MIN_SCORE ||
      point1.score > minConfidence ||
      point2.score > minConfidence
    ) {
      const alpha = Math.min(1, Math.max(0.15, avgScore));
      ctx.strokeStyle = `rgba(0,255,0,${alpha})`;
      ctx.lineWidth = Math.max(2, 1 + avgScore * 6);
      ctx.beginPath();
      ctx.moveTo(
        point1.position.x * finalScale + offsetX,
        point1.position.y * finalScale + offsetY
      );
      ctx.lineTo(
        point2.position.x * finalScale + offsetX,
        point2.position.y * finalScale + offsetY
      );
      ctx.stroke();
    }
  });

  // Draw head circle (center on average of available head keypoints: nose, leftEye, rightEye)
  const headParts = ["nose", "leftEye", "rightEye"];
  const headPoints = headParts
    .map((name) => keypoints.find((k) => k.part === name))
    .filter((k) => k && k.score > DRAW_MIN_SCORE);
  if (headPoints.length > 0) {
    const cx =
      headPoints.reduce((s, k) => s + k.position.x, 0) / headPoints.length;
    const cy =
      headPoints.reduce((s, k) => s + k.position.y, 0) / headPoints.length;
    // radius = max distance from center to head points, with minimum — make it noticeably bigger
    const maxDist = Math.max(
      ...headPoints.map((k) => Math.hypot(k.position.x - cx, k.position.y - cy))
    );
    const headRadius = Math.max(24, maxDist * 1.9) * finalScale; // larger head for clearer eyes/nose
    ctx.beginPath();
    ctx.strokeStyle = `rgba(0,255,0,0.95)`;
    ctx.lineWidth = 2;
    ctx.arc(
      cx * finalScale + offsetX,
      cy * finalScale + offsetY,
      headRadius,
      0,
      2 * Math.PI
    );
    ctx.stroke();

    // Draw eyes and nose if available, else approximate positions
    const leftEyeK = keypoints.find((k) => k.part === "leftEye");
    const rightEyeK = keypoints.find((k) => k.part === "rightEye");
    const noseK = keypoints.find((k) => k.part === "nose");
    // eyes
    const eyeSize = Math.max(3, headRadius * 0.12);
    if (leftEyeK && leftEyeK.score > DRAW_MIN_SCORE) {
      ctx.beginPath();
      ctx.fillStyle = "rgba(0,255,0,0.95)";
      ctx.arc(
        leftEyeK.position.x * finalScale + offsetX,
        leftEyeK.position.y * finalScale + offsetY,
        eyeSize,
        0,
        2 * Math.PI
      );
      ctx.fill();
    } else if (!leftEyeK) {
      // approximate left eye
      ctx.beginPath();
      ctx.fillStyle = "rgba(0,255,0,0.8)";
      // approximate eye position relative to head center
      ctx.arc(
        (cx - (headRadius / finalScale) * 0.25) * finalScale + offsetX,
        (cy - (headRadius / finalScale) * 0.15) * finalScale + offsetY,
        eyeSize,
        0,
        2 * Math.PI
      );
      ctx.fill();
    }
    if (rightEyeK && rightEyeK.score > DRAW_MIN_SCORE) {
      ctx.beginPath();
      ctx.fillStyle = "rgba(0,255,0,0.95)";
      ctx.arc(
        rightEyeK.position.x * finalScale + offsetX,
        rightEyeK.position.y * finalScale + offsetY,
        eyeSize,
        0,
        2 * Math.PI
      );
      ctx.fill();
    } else if (!rightEyeK) {
      ctx.beginPath();
      ctx.fillStyle = "rgba(0,255,0,0.8)";
      ctx.arc(
        (cx + (headRadius / finalScale) * 0.25) * finalScale + offsetX,
        (cy - (headRadius / finalScale) * 0.15) * finalScale + offsetY,
        eyeSize,
        0,
        2 * Math.PI
      );
      ctx.fill();
    }
    // nose
    if (noseK && noseK.score > DRAW_MIN_SCORE) {
      ctx.beginPath();
      ctx.fillStyle = "rgba(0,255,0,0.95)";
      ctx.arc(
        noseK.position.x * finalScale + offsetX,
        noseK.position.y * finalScale + offsetY,
        Math.max(2, headRadius * 0.08),
        0,
        2 * Math.PI
      );
      ctx.fill();
    } else {
      // approximate nose at center
      ctx.beginPath();
      ctx.fillStyle = "rgba(0,255,0,0.8)";
      ctx.arc(
        cx * finalScale + offsetX,
        (cy + (headRadius / finalScale) * 0.12) * finalScale + offsetY,
        Math.max(2, headRadius * 0.08),
        0,
        2 * Math.PI
      );
      ctx.fill();
    }
  }

  // Draw joints with confidence-based opacity and size
  keypoints.forEach((keypoint) => {
    if (!keypoint) return;
    const score = keypoint.score || 0;
    if (score < DRAW_MIN_SCORE) return; // skip very low confidence points
    // skip small dots on head (eyes/ears/nose) - head is represented by a clean circle
    const headSkip = ["nose", "leftEye", "rightEye", "leftEar", "rightEar"];
    if (headSkip.includes(keypoint.part)) return;
    const alpha = Math.min(1, Math.max(0.2, score));
    ctx.fillStyle = `rgba(0,255,0,${alpha})`;
    const size = Math.max(1.5, JOINT_SIZE * (0.8 + score));
    ctx.beginPath();
    ctx.arc(
      keypoint.position.x * finalScale + offsetX,
      keypoint.position.y * finalScale + offsetY,
      size,
      0,
      2 * Math.PI
    );
    ctx.fill();
  });

  // Classify and display pose
  const poseState = classifyPose(keypoints);
  // Draw pose label: separate styles for 'Partially Visible' and 'Waiting for pose detection...'
  ctx.textAlign = "center";
  const topOffset = 36;
  // Partially Visible: revert to previous bold white + green stroke style
  ctx.shadowBlur = 10;
  ctx.shadowColor = stickFigureColor;
  ctx.font = "bold 22px Arial";
  ctx.fillStyle = "#FFFFFF";
  if (partialVisible) {
    ctx.strokeStyle = stickFigureColor;
    ctx.lineWidth = 1.5;
    ctx.strokeText("Teilweise sichtbar", canvas.width / 2, topOffset);
    ctx.fillText("Teilweise sichtbar", canvas.width / 2, topOffset);
  }
  ctx.shadowBlur = 0;

  // Pose text (differentiate WAITING style)
  const poseText = poseState || POSE_STATES.WAITING;
  if (poseText === POSE_STATES.WAITING) {
    // Waiting: larger, italic, bluish
    ctx.font = "italic bold 30px Arial";
    ctx.fillStyle = "#A8C7FF";
    ctx.shadowBlur = 8;
    ctx.shadowColor = "rgba(100,120,255,0.6)";
    ctx.fillText(poseText, canvas.width / 2, topOffset + 48);
    ctx.shadowBlur = 0;
  } else {
    // Normal pose label
    ctx.font = "bold 26px Arial";
    ctx.fillStyle = "#FFFFFF";
    ctx.strokeStyle = stickFigureColor;
    ctx.lineWidth = 2;
    ctx.shadowBlur = 6;
    ctx.shadowColor = "rgba(0,0,0,0.6)";
    ctx.strokeText(poseText, canvas.width / 2, topOffset + 48);
    ctx.fillText(poseText, canvas.width / 2, topOffset + 48);
    ctx.shadowBlur = 0;
  }

  // system messages disabled (handled via DOM or turned off)

  // Draw combo indicator
}

// Main detection loop
async function detectPose() {
  console.log("PoseNet wird geladen...");
  // Load PoseNet model with improved settings for performance
  const net = await posenet.load({
    architecture: "MobileNetV1",
    outputStride: 16,
    inputResolution: { width: 320, height: 240 }, // lower resolution for speed
    multiplier: 0.5, // faster but acceptable accuracy
    quantBytes: 2, // balance between precision and performance
  });
  console.log("PoseNet geladen");

  // No system messages needed (removed)

  // detection throttle timestamp
  let lastDetectionTime = 0;

  async function poseDetectionFrame() {
    try {
      // Throttle heavy pose estimation to DETECTION_INTERVAL_MS
      const now = Date.now();
      let poses = [];
      if (!lastDetectionTime) lastDetectionTime = 0;
      if (now - lastDetectionTime >= DETECTION_INTERVAL_MS) {
        poses = await net.estimateMultiplePoses(video, {
          flipHorizontal: true,
          maxDetections: 2, // limit detections for performance
          scoreThreshold: 0.35, // slightly lower to catch partial poses
          nmsRadius: 30,
        });
        lastDetectionTime = now;
      } else {
        // reuse previous detection if exists for smooth drawing
        poses = previousPoses || [];
      }

      // Enhanced pose filtering and validation
      const validPoses = poses.filter((pose) => {
        const keypoints = pose.keypoints;
        const avgConfidence =
          keypoints.reduce((sum, kp) => sum + kp.score, 0) / keypoints.length;

        // Check core body points specifically
        const corePoints = [
          "leftShoulder",
          "rightShoulder",
          "leftHip",
          "rightHip",
        ];
        const coreConfidence =
          keypoints
            .filter((kp) => corePoints.includes(kp.part))
            .reduce((sum, kp) => sum + kp.score, 0) / corePoints.length;

        return (
          avgConfidence > MIN_POSE_CONFIDENCE && coreConfidence > minConfidence
        );
      });

      // Update simple person detection state
      const personCount = validPoses.length;
      isPersonDetected = personCount > 0;

      // Clear canvas
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      // Draw person presence status (German)
      ctx.textAlign = "center";
      ctx.font = "bold 28px Arial";
      const visibleCount = poseTracks.filter((t) => !t.hidden).length;
      const statusText = !isPersonDetected
        ? POSE_STATES.NO_PERSON
        : visibleCount > 1
        ? `${visibleCount} Personen erkannt`
        : POSE_STATES.PERSON_DETECTED;
      ctx.fillStyle = isPersonDetected ? "#FFFFFF" : "#A8C7FF";
      ctx.shadowBlur = 8;
      ctx.shadowColor = isPersonDetected
        ? "rgba(0,0,0,0.6)"
        : "rgba(100,120,255,0.6)";
      ctx.fillText(statusText, canvas.width / 2, 40);
      ctx.shadowBlur = 0;

      // --- Track management: match detections to persistent tracks for smoothing ---
      // reuse `now` from detection throttling above

      // Build detections array from valid poses (center and bbox)
      const detections = validPoses.map((p) => {
        const pts = p.keypoints;
        const xs = pts.map((k) => k.position.x);
        const ys = pts.map((k) => k.position.y);
        const minX = Math.min(...xs),
          maxX = Math.max(...xs);
        const minY = Math.min(...ys),
          maxY = Math.max(...ys);
        const cx = (minX + maxX) / 2;
        const cy = (minY + maxY) / 2;
        const area = (maxX - minX) * (maxY - minY);
        const avgScore = pts.reduce((s, k) => s + k.score, 0) / pts.length;
        return { pose: p, cx, cy, minX, minY, maxX, maxY, area, avgScore };
      });

      // Mark all tracks as not updated this frame
      poseTracks.forEach((t) => (t.updated = false));

      // Match detections to existing tracks
      detections.forEach((det) => {
        let best = null;
        let bestDist = Infinity;
        poseTracks.forEach((track) => {
          const dx = det.cx - track.cx;
          const dy = det.cy - track.cy;
          const d = Math.hypot(dx, dy);
          if (d < bestDist && d < MATCH_DISTANCE) {
            bestDist = d;
            best = track;
          }
        });

        if (best) {
          // update existing track with smoothing, but detect stationary state to avoid jitter
          // compute average displacement between track and detection
          let sumDist = 0,
            cnt = 0;
          best.keypoints.forEach((tkp, i) => {
            const dkp = det.pose.keypoints[i];
            if (!dkp) return;
            const dx = tkp.position.x - dkp.position.x;
            const dy = tkp.position.y - dkp.position.y;
            sumDist += Math.hypot(dx, dy);
            cnt++;
          });
          const avgDist = cnt > 0 ? sumDist / cnt : 0;
          // stronger smoothing when stationary, but allow limbs (elbows/wrists) to update faster
          const isStationary = avgDist < STATIONARY_THRESHOLD;
          const holdSmooth = isStationary ? 0.999 : TRACK_SMOOTH; // stronger hold when stationary to reduce shake
          best.keypoints.forEach((tkp, i) => {
            const dkp = det.pose.keypoints[i];
            if (!dkp) return;
            // reduce smoothing (more responsive) for limb endpoints so arms match real length
            const limbParts = [
              "leftWrist",
              "rightWrist",
              "leftElbow",
              "rightElbow",
            ];
            // limbs should be responsive when moving, but reasonably stable when stationary
            const partSmooth = limbParts.includes(dkp.part)
              ? isStationary
                ? 0.98
                : 0.18
              : holdSmooth;
            tkp.position.x =
              tkp.position.x * partSmooth + dkp.position.x * (1 - partSmooth);
            tkp.position.y =
              tkp.position.y * partSmooth + dkp.position.y * (1 - partSmooth);
            // smooth score slowly
            tkp.score = Math.max(tkp.score * 0.92, dkp.score);
          });
          best.cx = det.cx;
          best.cy = det.cy;
          best.minX = det.minX;
          best.maxX = det.maxX;
          best.minY = det.minY;
          best.maxY = det.maxY;
          best.area = det.area;
          best.avgScore = det.avgScore;
          best.lastUpdate = now;
          best.updated = true;
        } else {
          // create new track
          const newTrack = {
            id: nextTrackId++,
            keypoints: det.pose.keypoints.map((k) => ({
              position: { x: k.position.x, y: k.position.y },
              score: k.score,
              part: k.part,
            })),
            cx: det.cx,
            cy: det.cy,
            minX: det.minX,
            maxX: det.maxX,
            minY: det.minY,
            maxY: det.maxY,
            area: det.area,
            avgScore: det.avgScore,
            lastUpdate: now,
            updated: true,
            hidden: false,
          };
          poseTracks.push(newTrack);
        }
      });

      // Remove stale tracks
      poseTracks = poseTracks.filter(
        (t) => now - t.lastUpdate <= TRACK_PERSIST_MS
      );

      // Occlusion handling: if tracks overlap heavily, hide the smaller/less confident one
      for (let i = 0; i < poseTracks.length; i++) {
        poseTracks[i].hidden = false; // reset
      }
      for (let i = 0; i < poseTracks.length; i++) {
        for (let j = i + 1; j < poseTracks.length; j++) {
          const A = poseTracks[i];
          const B = poseTracks[j];
          const interMinX = Math.max(A.minX, B.minX);
          const interMinY = Math.max(A.minY, B.minY);
          const interMaxX = Math.min(A.maxX, B.maxX);
          const interMaxY = Math.min(A.maxY, B.maxY);
          const interW = Math.max(0, interMaxX - interMinX);
          const interH = Math.max(0, interMaxY - interMinY);
          const interArea = interW * interH;
          const minArea = Math.max(1, Math.min(A.area || 1, B.area || 1));
          if (interArea / minArea > OCCLUSION_OVERLAP) {
            // decide which to hide: prefer higher avgScore and larger area
            if (
              (A.avgScore || 0) > (B.avgScore || 0) ||
              (A.area || 0) > (B.area || 0)
            ) {
              B.hidden = true;
            } else {
              A.hidden = true;
            }
          }
        }
      }

      // Draw stick figures for visible tracks only
      poseTracks.forEach((track) => {
        if (!track.hidden) {
          // construct a pose-like object expected by drawStickFigure
          const poseLike = {
            keypoints: track.keypoints.map((k) => ({
              part: k.part,
              position: k.position,
              score: k.score,
            })),
          };
          const prevLike = track.previousPose
            ? { keypoints: track.previousPose }
            : null;
          drawStickFigure(poseLike, prevLike);
          // save previous
          track.previousPose = poseLike.keypoints.map((k) => ({
            part: k.part,
            position: { x: k.position.x, y: k.position.y },
            score: k.score,
          }));
        }
      });

      // keep previousPoses as a simple backup
      previousPoses = validPoses.map((p) => (p.pose ? p.pose : p));
    } catch (error) {
      console.error("Error in pose detection:", error);
    }

    // Continue detection
    requestAnimationFrame(poseDetectionFrame);
  }

  poseDetectionFrame();
}

// Start the application
async function init() {
  try {
    console.log("Initializing application...");

    // Initialize webcam container reference
    webcamContainer = document.getElementById("webcam-container");

    // Set initial canvas size
    updateCanvasSize();

    // Make sure we have video element
    video.style.width = "100%";
    video.style.height = "100%";
    video.style.display = "none"; // Will show when ready

    // Setup camera first (should already have permission from requestCamera)
    const videoElement = await setupCamera();
    console.log("Camera setup complete");

    // Wait for video to be ready
    await new Promise((resolve) => {
      videoElement.onloadeddata = () => {
        console.log("Video ist bereit");
        resolve();
      };
    });

    // Start video playback
    await videoElement.play();
    console.log("Video läuft");

    // Show video element
    video.style.display = "block";

    // Enable control buttons
    if (recordButton) {
      recordButton.disabled = false;
    }
    if (captureButton) {
      captureButton.disabled = false;
    }

    isRunning = true;
    startButton.textContent = "Stop";

    // Start pose detection
    console.log("Starting pose detection...");
    await detectPose();
  } catch (error) {
    console.error("Fehler beim Initialisieren:", error);
    const container = document.getElementById("container");
    container.innerHTML += `
      <div style="color: white; position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%); z-index: 3; background: rgba(0,0,0,0.8); padding: 20px; border-radius: 10px;">
        Fehler: Bitte stellen Sie sicher, dass Sie die Kamera-Berechtigung erteilt haben und einen unterstützten Browser verwenden.
        <br><br>
        <button onclick="requestCamera()" class="btn">Erneut versuchen</button>
      </div>`;

    // Reset application state
    resetApp();
  }
}
// Kamera-Erlaubnis wird nur durch Klick auf den Button angefordert.
// Automatische Anforderung beim Laden wurde entfernt, damit der Benutzer ausdrücklich bestätigen muss.

// Camera permission handling
async function requestCamera() {
  // Create or get the permission div
  let permissionDiv = document.getElementById("cameraPermission");
  if (!permissionDiv) {
    permissionDiv = document.createElement("div");
    permissionDiv.id = "cameraPermission";
    permissionDiv.style.position = "absolute";
    permissionDiv.style.top = "50%";
    permissionDiv.style.left = "50%";
    permissionDiv.style.transform = "translate(-50%, -50%)";
    permissionDiv.style.backgroundColor = "rgba(0,0,0,0.8)";
    permissionDiv.style.padding = "20px";
    permissionDiv.style.borderRadius = "10px";
    permissionDiv.style.zIndex = "1000";
    document.querySelector(".container").appendChild(permissionDiv);
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: {
        width: 640,
        height: 480,
        facingMode: "user",
      },
      audio: false,
    });

    // attach stream to video so setupCamera can reuse it and avoid double prompts
    try {
      video.srcObject = stream;
      video.style.display = "block"; // Make video visible
    } catch (e) {
      console.warn("Could not set video.srcObject", e);
    }

    // Hide the permission dialog
    permissionDiv.style.display = "none";

    // Initialize the application
    await init();
  } catch (error) {
    console.error("Fehler beim Zugriff auf die Kamera:", error);
    permissionDiv.innerHTML = `
      <h2>Kamera-Zugriff verweigert</h2>
      <p>Bitte aktivieren Sie den Kamera-Zugriff in Ihren Browser-Einstellungen, um die Anwendung zu nutzen.</p>
      <button onclick="requestCamera()" class="btn">Erneut versuchen</button>
    `;
    permissionDiv.style.display = "block";
  }
}

// Update setupCamera function to use existing stream
async function setupCamera() {
  video.srcObject =
    video.srcObject ||
    (await navigator.mediaDevices.getUserMedia({
      video: {
        width: 640,
        height: 480,
        facingMode: "user",
      },
      audio: false,
    }));

  // Keep video element hidden
  video.style.display = "none";

  return new Promise((resolve) => {
    video.onloadedmetadata = () => {
      video.width = 640;
      video.height = 480;
      // Set canvas size to match video
      canvas.width = video.width;
      canvas.height = video.height;
      resolve(video);
    };
  });
}

// Initialize everything when DOM is ready
document.addEventListener("DOMContentLoaded", function () {
  console.log("DOM ready, initializing components...");

  // Make sure we have all required elements
  if (!video || !canvas || !startButton) {
    console.error("Required elements not found!");
    return;
  }

  // Set up canvas
  updateCanvasSize();
  window.addEventListener("resize", updateCanvasSize);

  // Make start button ready
  startButton.textContent = "Start";
  console.log("Components initialized");
});

// Reset application state
function resetApp() {
  isRunning = false;

  // Stop recording if active
  if (isRecording) {
    stopRecording();
    recordButton.textContent = "Start Recording";
    recordButton.classList.remove("recording");
    isRecording = false;
  }

  // Disable recording and capture buttons
  if (recordButton) {
    recordButton.disabled = true;
  }
  if (captureButton) {
    captureButton.disabled = true;
  }

  // Stop media streams
  if (video.srcObject) {
    const tracks = video.srcObject.getTracks();
    tracks.forEach((track) => track.stop());
    video.srcObject = null;
  }

  // Clear canvas
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  // Reset tracked states
  isPersonDetected = false;
  isMultiplePeopleMode = false;
  poseTracks = [];
  previousPoses = [];

  // Update UI
  startButton.textContent = "Start";
  statusDiv.textContent = "Waiting to start...";
}
