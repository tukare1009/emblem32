// The few helpers the app is written with. Text always goes in as text, never as markup.

const SVG = "http://www.w3.org/2000/svg";

function build(node, attrs, children) {
  for (const [name, value] of Object.entries(attrs ?? {})) {
    if (value === undefined || value === null || value === false) continue;
    if (name.startsWith("on")) node.addEventListener(name.slice(2), value);
    else node.setAttribute(name, value === true ? "" : value);
  }
  node.append(...children.flat(4).filter((c) => c !== null && c !== undefined && c !== false));
  return node;
}

export const h = (tag, attrs, ...children) => build(document.createElement(tag), attrs, children);
export const s = (tag, attrs, ...children) => build(document.createElementNS(SVG, tag), attrs, children);
export const $ = (selector) => document.querySelector(selector);
export const clamp = (v, low, high) => Math.min(high, Math.max(low, v));

export async function ask(method, path, body, headers = {}) {
  let reply;
  try {
    reply = await fetch(path, {
      method,
      headers: { "X-Emblem32": "1", ...headers },
      body: body === undefined || body instanceof Blob ? body : JSON.stringify(body),
    });
  } catch {
    throw Object.assign(new Error("The app is not answering. Check that emblem32 is still running on the computer."), { away: true });
  }
  const value = await reply.json().catch(() => ({}));
  if (!reply.ok) throw new Error(value.error ?? `The app answered with an error (${reply.status}).`);
  return value;
}

let hush;
export function say(message) {
  $("#say").textContent = message;
  clearTimeout(hush);
  hush = setTimeout(() => ($("#say").textContent = ""), Math.max(3000, message.length * 70));
}
