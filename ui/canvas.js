// This runs inside gr.HTML. Gradio supplies element and the Python server functions.
const $ = selector => element.querySelector(selector);
const tabs = [...element.querySelectorAll('[role=tab]')];
function selectTab(active) {
  for (const tab of tabs) {
    const selected = tab === active;
    tab.setAttribute("aria-selected", String(selected));
    tab.tabIndex = selected ? 0 : -1;
    $("#" + tab.getAttribute("aria-controls")).hidden = !selected;
  }
}
for (const tab of tabs) {
  tab.onclick = () => selectTab(tab);
  tab.onkeydown = event => {
    if (["ArrowRight", "ArrowLeft", "Home", "End"].includes(event.key)) {
      event.preventDefault();
      const other = tabs[event.key === "Home" ? 0 : event.key === "End" ? 1 : + (tab === tabs[0])];
      selectTab(other);
      other.focus();
    }
  };
}

const board = $("#ink");
const ctx = board.getContext("2d");
const {width, height} = board;
const size = $("#size"), tip = $("#brush-tip");
const rows = [...element.querySelectorAll("#scores li")];
const guessButton = $("#guess"), randomButton = $("#random");
const prompt = $("#explanation").textContent, mapPrompt = $("#map-info").textContent;
const strokes = [];
let sample = null, pointer = null, revision = 0;

function updateSize() {
  $("#size-value").textContent = size.value + " px";
  size.style.setProperty("--fill", (size.value - size.min) * 100 / (size.max - size.min) + "%");
  tip.style.width = tip.style.height = size.value + "px";
}
size.oninput = updateSize;
updateSize();

function notice(text) {
  $("#notice").textContent = text;
  $("#notice").hidden = !text;
}
function busy(value) {
  guessButton.disabled = value;
  $("#guess span").textContent = value ? "Guessing…" : "Guess the Number";
}

// Invalidate both visible results and in-flight responses, even before pointerup.
function changed() {
  revision++;
  busy(false);
  randomButton.disabled = false;
  notice("");
  const blank = !sample && !strokes.length;
  $("#undo").disabled = !strokes.length;
  $("#clear").disabled = blank;
  $("#hint").toggleAttribute("hidden", !blank);
  $("#paper").classList.toggle("used", !blank);
  $("#sample-tag").hidden = !sample || !!strokes.length;
  $("#truth").hidden = true;
  $("#truth").textContent = "";
  $("#digit").textContent = "?";
  $("#digit").setAttribute("aria-label", "No prediction");
  $("#percent").textContent = "—";
  $(".result").classList.remove("guessed");
  for (const row of rows) {
    row.classList.remove("winner");
    row.querySelector(".track span").style.width = "0";
    row.querySelector("output").textContent = "—";
  }
  $("#preview img").hidden = true;
  $("#preview img").removeAttribute("src");
  $("#explanation").textContent = prompt;
  $("#map-info").textContent = mapPrompt;
  $("#maps").replaceChildren();
}

function point(e) {
  const rect = board.getBoundingClientRect();
  return [(e.clientX - rect.left) * width / rect.width, (e.clientY - rect.top) * height / rect.height];
}
function segment(stroke, from, to) {
  ctx.beginPath();
  if (!from) {
    ctx.arc(...to, stroke.diameter / 2, 0, 2 * Math.PI);
    ctx.fill();
  } else {
    ctx.lineWidth = stroke.diameter;
    ctx.lineCap = "round";
    ctx.moveTo(...from);
    ctx.lineTo(...to);
    ctx.stroke();
  }
}
function renderBoard() {
  ctx.clearRect(0, 0, width, height);
  if (sample) {
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(sample.image, 0, 0, width, height);
  }
  for (const stroke of strokes) {
    stroke.points.forEach((p, i, a) => segment(stroke, a[i - 1], p));
  }
  changed();
}
function append(e) {
  const stroke = strokes[strokes.length - 1], p = point(e);
  const last = stroke.points[stroke.points.length - 1];
  segment(stroke, last, p);
  stroke.points.push(p);
}

board.onpointerdown = e => {
  if (e.button !== 0 || pointer !== null) return;
  e.preventDefault();
  tip.hidden = true;
  pointer = e.pointerId;
  board.setPointerCapture(pointer);
  strokes.push({diameter: size.value * width / board.getBoundingClientRect().width, points: []});
  changed();
  append(e);
};
board.onpointermove = e => {
  if (e.pointerId === pointer) {
    const points = e.getCoalescedEvents?.();
    for (const move of points?.length ? points : [e]) append(move);
  } else if (pointer === null && e.pointerType === "mouse") {
    const rect = board.getBoundingClientRect();
    tip.hidden = false;
    tip.style.left = (e.clientX - rect.left) + "px";
    tip.style.top = (e.clientY - rect.top) + "px";
  }
};
board.onpointerleave = () => { tip.hidden = true; };
board.onpointerup = e => {
  if (pointer !== e.pointerId) return;
  append(e);
  pointer = null;
};
board.onpointercancel = board.onlostpointercapture = e => {
  if (pointer === e.pointerId) pointer = null;
};
$("#undo").onclick = () => {
  pointer = null;
  strokes.pop();
  renderBoard();
};
$("#clear").onclick = () => {
  pointer = null;
  sample = null;
  strokes.length = 0;
  renderBoard();
};
element.ownerDocument.addEventListener("keydown", event => {
  if (!element.isConnected || $("#draw").hidden) return;
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "z" && !event.shiftKey) {
    event.preventDefault();
    $("#undo").click();
  }
});

randomButton.onclick = async () => {
  if (pointer !== null) return;
  const ticket = ++revision;
  busy(false);
  randomButton.disabled = true;
  guessButton.disabled = true;
  notice("");
  try {
    const data = await server.random_test_digit(sample?.index ?? null);
    const image = new Image();
    image.src = data.display;
    await image.decode();
    if (ticket !== revision) return;
    sample = {index: data.index, image};
    strokes.length = 0;
    renderBoard();
  } catch (error) {
    if (ticket === revision) notice("Could not load a test digit. Try again.");
    console.error(error);
  } finally {
    if (ticket === revision) {
      randomButton.disabled = false;
      busy(false);
    }
  }
};

function showMaps(maps) {
  $("#map-info").textContent = "The four channels with the highest mean activation in each layer. Brighter pixels indicate stronger responses.";
  $("#maps").replaceChildren();
  for (const [name, channels] of Object.entries(maps)) {
    const group = document.createElement("div");
    const title = document.createElement("h4");
    title.textContent = name;
    group.append(title);
    for (const channel of channels) {
      const figure = document.createElement("figure"), img = new Image();
      const caption = document.createElement("figcaption");
      caption.textContent = "Ch " + channel.channel;
      img.alt = name + " channel " + channel.channel;
      img.src = channel.image;
      figure.append(img, caption);
      group.append(figure);
    }
    $("#maps").append(group);
  }
}

function showPrediction(answer) {
  $("#digit").textContent = answer.digit;
  $("#digit").setAttribute("aria-label", "Predicted digit " + answer.digit);
  $("#percent").textContent = answer.confidence.toFixed(2) + "%";
  $(".result").classList.add("guessed");
  const isTest = answer.label !== null;
  $("#truth").hidden = !isTest;
  $("#truth").textContent = isTest ? "True label · " + answer.label : "";
  rows.forEach((row, i) => {
    const percent = answer.scores[i] * 100;
    row.classList.toggle("winner", i === answer.digit);
    row.querySelector(".track span").style.width = percent + "%";
    row.querySelector("output").textContent = percent.toFixed(2) + "%";
  });
  $("#preview img").src = answer.preview;
  $("#preview img").hidden = false;
  $("#explanation").textContent = isTest
    ? "The original MNIST test image is normalized directly, with no cropping or resizing."
    : "The ink is inverted, cropped, scaled to fit 20 × 20 pixels and centered by intensity on a black 28 × 28 image.";
  showMaps(answer.maps);
  if (window.matchMedia("(max-width: 800px)").matches) {
    $(".prediction").scrollIntoView({block: "nearest"});
  }
}

guessButton.onclick = async () => {
  if (pointer !== null) return;
  const ticket = ++revision;
  busy(true);
  notice("");
  try {
    // CSS guides are outside the transparent composite. An edited sample is a drawing.
    const canvas = sample && !strokes.length
      ? {index: sample.index}
      : {composite: board.toDataURL("image/png")};
    const answer = await server.guess(canvas);
    if (ticket !== revision) return;
    if (answer.message) notice(answer.message);
    else showPrediction(answer);
  } catch (error) {
    if (ticket === revision) notice("Could not reach the model. Try again.");
    console.error(error);
  } finally {
    if (ticket === revision) busy(false);
  }
};
