import fs from 'node:fs/promises';
import path from 'node:path';
import os from 'node:os';
import { pathToFileURL } from 'node:url';

const moduleDir = process.env.NAIN_NODE_MODULES ?? path.join(os.homedir(),
  '.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules');
const { Workbook, SpreadsheetFile } = await import(pathToFileURL(
  path.join(moduleDir, '@oai/artifact-tool/dist/artifact_tool.mjs')).href);
let input = '';
for await (const chunk of process.stdin) input += chunk;
const sheets = JSON.parse(input);
const output = process.argv[2];
const workbook = Workbook.create();
for (const { name, values } of sheets) {
  const sheet = workbook.worksheets.add(name);
  sheet.showGridLines = false;
  sheet.getRange('A1:E1').values = [[
    'NP radius (A)', 'NP diameter (nm)',
    'Contact area, delta=0.5 (A^2)', 'Contact area, delta=1.0 (A^2)',
    'Contact area, delta=1.5 (A^2)',
  ]];
  const last = values.length + 1;
  sheet.getRange(`A2:E${last}`).values = values;
  sheet.getRange(`B2:B${last}`).formulas = values.map((_, i) => [`=A${i + 2}/5`]);
  sheet.getRange(`A1:E${last}`).format.font = { name: 'Arial', size: 11 };
  sheet.getRange(`A1:E${last}`).format.rowHeight = 23;
  sheet.getRange('A1:E1').format = {
    fill: '#243F60', font: { name: 'Arial', size: 11, bold: true, color: '#FFFFFF' },
    wrapText: true, rowHeight: 44, horizontalAlignment: 'center', verticalAlignment: 'center',
  };
  sheet.getRange('A1:B1').format.columnWidth = 21;
  sheet.getRange('C1:E1').format.columnWidth = 29;
  sheet.getRange(`A2:B${last}`).setNumberFormat('0.0');
  sheet.getRange(`C2:E${last}`).setNumberFormat('0.0000');
  for (let row = 2; row <= last; row += 2)
    sheet.getRange(`A${row}:E${row}`).format.fill = '#F0F4F8';
}
workbook.recalculate();
for (const { name, values } of sheets) {
  const actual = workbook.worksheets.getItem(name).getRange(`A2:E${values.length + 1}`).values;
  for (let row = 0; row < values.length; row++)
    for (let col = 0; col < 5; col++)
      if (Math.abs(actual[row][col] - values[row][col]) > 1e-8)
        throw new Error(`Workbook value mismatch: ${name}, row ${row + 2}, col ${col + 1}`);
}
console.log((await workbook.inspect({kind: 'match',
  searchTerm: '#REF!|#DIV/0!|#VALUE!|#NAME\\?|#NUM!',
  options: { useRegex: true, maxResults: 10 }, summary: 'Formula errors'})).ndjson);
if (process.env.NAIN_PREVIEW_DIR) {
  await fs.mkdir(process.env.NAIN_PREVIEW_DIR, {recursive: true});
  for (const { name } of sheets) {
    const image = await workbook.render({sheetName: name, range: 'A1:E15', scale: 1, format: 'png'});
    await fs.writeFile(path.join(process.env.NAIN_PREVIEW_DIR, `${name}.png`),
      new Uint8Array(await image.arrayBuffer()));
  }
}
await (await SpreadsheetFile.exportXlsx(workbook)).save(output);
console.log(`Saved ${sheets.length} NaIn sheets to ${output}`);
