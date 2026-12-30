import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { readFileSync, mkdirSync } from 'node:fs'
import { resolve, join } from 'node:path'
import { pathToFileURL } from 'node:url'
import { ToolsService, projectToolSchema } from '@deepseek-ai/dsh-tools'
import semver from 'semver'

const read = file => readFileSync(file, 'utf8')
const modules = resolve(process.env.DSH_MODULES || 'node_modules', '@deepseek-ai')
const host = name => JSON.parse(read(join(modules, name, 'package.json')))
const types = (name, file = 'index') => read(join(modules, name, 'lib/types', file + '.d.ts'))
const plugin = JSON.parse(read('package.json'))
const version = process.env.DSH_VERSION
assert.equal(host('dsh').version, version)
assert.equal(host('dsh-tools').version, version)
assert(semver.satisfies(process.version, host('dsh').engines.node), 'Node version unsupported by DSH')
if (plugin.engines?.dsh) assert(semver.satisfies(version, plugin.engines.dsh, {includePrerelease:true}), 'engines.dsh excludes ' + version)
for (const [name, range] of Object.entries(plugin.peerDependencies ?? {})) {
  if (!name.startsWith('@deepseek-ai/')) continue
  const actual = host(name.split('/')[1]).version
  assert(semver.satisfies(actual, range), name + '@' + actual + ' outside peer range ' + range)
}
const home = process.env.DSH_HOME
mkdirSync(home, {recursive:true})
const patch = resolve(plugin.dsh.bundle.patch)
const id = read(patch).match(/^\s*- id: ([\w-]+)/m)?.[1]
assert(id, 'Plugin patch has no entry ID')
const cli = join(modules, 'dsh/lib/bin.js')
function dump(...patches) {
  return execFileSync(process.execPath, [cli, '--profile', 'headless', ...patches.flatMap(f => ['--patch', f]), '--dump-config'],
    {encoding:'utf8', timeout:60000, maxBuffer:8388608}).split(/^- id: /m)
}
function row(rows, key) {
  const matches = rows.filter(r => r.split(/\r?\n/)[0] === key)
  assert.equal(matches.length, 1, 'Expected exactly one profile entry for ' + key)
  return matches[0]
}
row(dump(patch), id)
console.log('DSH profile contains', id)

// Exercise DSH's own validation and schema projection with in-memory storage.
// This is not a running agent. No model, training job or external service is invoked.
const tools = new Map(), routes = [], hooks = new Map(), commands = []
const service = {
  read: fn => fn(), ownLayer: () => undefined,
  layers: {effect: (_, fn) => fn({tools: {insert(name, tool) {
    assert(!tools.has(name), 'Duplicate tool ' + name)
    tools.set(name, tool)
    return () => tools.delete(name)
  }}})}
}
const ctx = {
  get: () => undefined, effect: fn => fn(),
  tools: {
    register: tool => ToolsService.prototype.register.call(service, tool),
    get: name => tools.get(name)
  },
  commands: {register(command) { commands.push(command.name); return () => {} }},
  inject: (keys, fn) => keys.includes('webServer') && fn(ctx),
  webServer: {register(route) { routes.push(route); return () => {} }},
  on(event, handler) { hooks.set(event, handler); return () => {} }
}
const entry = await import(pathToFileURL(resolve(plugin.main || 'index.js')))
await entry.apply(ctx, {})
assert(tools.size > 0, 'Plugin registered no tools')
for (const tool of tools.values()) projectToolSchema(tool, false)
console.log('Validated tools:', [...tools.keys()])
assert.match(types('dsh-host-webserver'), /register\(\w+: WebRoute/)
assert.match(types('dsh-host-webserver'), /WebRouteKind\s*=.*['"]exact['"]/)
assert.match(types('dsh-client-ui-sidebar', 'client/contract/slots'), /['"]sidebar\.panellist['"]/)
assert(routes.length > 0 && routes.every(r => r.kind === 'exact' && typeof r.handler === 'function'), 'Web routes unavailable')
console.log('Registered HTTP routes:', routes.map(r => r.path))
const report = await tools.get('train_check').execute({ maxSeqLen: 1024 })
assert.match(report.markdown, /QLORA/i)
assert.match(report.markdown, /seq 1024/)
console.log('train_check returned a QLoRA memory estimate')
