const katex = require(process.argv[2] + '/node_modules/katex');
const items = JSON.parse(require('fs').readFileSync(process.argv[3], 'utf8'));
const errors = [];
for (const [line, display, tex] of items) {
  try {
    katex.renderToString(tex, {displayMode: display, throwOnError: true, strict: false});
  } catch (e) { errors.push([line, tex.slice(0, 90), String(e.message).slice(0, 160)]); }
}
console.log(JSON.stringify(errors));
