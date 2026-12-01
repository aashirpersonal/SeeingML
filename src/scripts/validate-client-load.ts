import { readFileSync, readdirSync, statSync } from 'fs'
import { join } from 'path'

const CONTENT_DIR = 'src/content'
const errors: string[] = []

function walkMdx(dir: string): string[] {
  const files: string[] = []
  for (const entry of readdirSync(dir)) {
    const full = join(dir, entry)
    if (statSync(full).isDirectory()) {
      files.push(...walkMdx(full))
    } else if (full.endsWith('.mdx')) {
      files.push(full)
    }
  }
  return files
}

const mdxFiles = walkMdx(CONTENT_DIR)

for (const file of mdxFiles) {
  const content = readFileSync(file, 'utf8')
  const figureCanvasMatches = content.matchAll(/<FigureCanvas(?![^>]*client:load)[^>]*>/g)
  for (const match of figureCanvasMatches) {
    if (!match[0].includes('figureId')) continue
    errors.push(`${file}: FigureCanvas missing client:load — "${match[0].slice(0, 80)}..."`)
  }
}

if (errors.length > 0) {
  console.error('\n❌ FigureCanvas components missing client:load:\n')
  for (const err of errors) console.error(`  ${err}`)
  console.error(`\n${errors.length} violation(s) found.\n`)
  process.exit(1)
} else {
  console.log(`✅ All FigureCanvas components have client:load (${mdxFiles.length} MDX files checked)`)
}
