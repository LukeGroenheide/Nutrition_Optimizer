// Local schema compilation only: no gateway, credentials, inference or tools.
import fs from 'node:fs';
import { pathToFileURL } from 'node:url';
const { n: validateJsonSchemaValue } = await import(pathToFileURL(process.argv[2]).href);
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
process.stdout.write(JSON.stringify(input.payloads.map(value => validateJsonSchemaValue({
  schema: input.schema, cacheKey: 'phase3c-offline', cache: false, value
}).ok)));
