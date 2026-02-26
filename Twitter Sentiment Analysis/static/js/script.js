const emojis = [
    "😊","😡","😐","💬","📊","📈","🔍","🤖","📱",
    "👍","👎","💡","📢","#️⃣","🧠","📉","🔥","✨",
    "💻","📍","📎","📲","📡","🧾","📋"
];

const container = document.getElementById("emoji-container");

for (let i = 0; i < 40; i++) {
    let span = document.createElement("span");
    span.innerText = emojis[Math.floor(Math.random() * emojis.length)];
    span.classList.add("floating-emoji");

    span.style.left = Math.random() * 100 + "vw";
    span.style.top = Math.random() * 100 + "vh";
    span.style.fontSize = (20 + Math.random() * 40) + "px";
    span.style.animationDuration = (4 + Math.random() * 6) + "s";

    container.appendChild(span);
}