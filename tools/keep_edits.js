// Phase 8: protects the report, the slides and the script against being overwritten after someone edited them by hand.
//
// Each build records the SHA-256 of what it wrote in submission/source/generated.json. If the file on disk has another
// hash, or no hash is recorded, somebody changed it: the build stops and leaves the file alone.
//   --out <file>   build a fresh copy somewhere else (to compare, or to copy a paragraph from it)
//   --force        overwrite the edited file anyway
const crypto = require('crypto');
const fs = require('fs');
const path = require('path');

const ROOT = path.resolve(__dirname, '..');
const LIST = path.join(ROOT, 'submission', 'source', 'generated.json');
const name = (file) => path.relative(ROOT, file).replace(/\\/g, '/');
const read = () => (fs.existsSync(LIST) ? JSON.parse(fs.readFileSync(LIST, 'utf8')) : {});
const hash = (file) => crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');
const elsewhere = () => process.argv.indexOf('--out');

/** The file to write: the usual one, or the one after --out. */
exports.target = (file) => (elsewhere() > 0 ? path.resolve(process.argv[elsewhere() + 1]) : file);

/** Stops the build if one of the files holds edits made by hand. */
exports.check = (...files) => {
  if (elsewhere() > 0 || process.argv.includes('--force')) return;
  for (const file of files.filter((x) => fs.existsSync(x))) {
    let reason = '';
    try {
      if (hash(file) !== read()[name(file)]) reason = 'was edited after the last build';
    } catch (e) {
      reason = `cannot be read (${e.code}); it is probably open in Office`;
    }
    if (reason) {
      console.error(`${name(file)} ${reason}, so nothing was overwritten.\nUse --out <file> for a fresh copy elsewhere, or --force to replace the edited file.`);
      process.exit(2);
    }
  }
};

/** Remembers what this build wrote. */
exports.record = (...files) => {
  if (elsewhere() > 0) return;
  const all = read();
  for (const file of files) all[name(file)] = hash(file);
  fs.writeFileSync(LIST, `${JSON.stringify(all, null, 1)}\n`);
};
