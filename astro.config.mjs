import { defineConfig } from 'astro/config';
import mdx from '@astrojs/mdx';
import svelte from '@astrojs/svelte';
import sitemap from '@astrojs/sitemap';
import mermaid from 'astro-mermaid';
import compressor from 'astro-compressor';
import generateLlmsTxt from './plugins/astro/generate-llms-txt.mjs';
import generateOgImages from './plugins/astro/generate-og-images.mjs';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import remarkFootnotes from 'remark-footnotes';
import rehypeSlug from 'rehype-slug';
import rehypeAutolinkHeadings from 'rehype-autolink-headings';
import rehypeCitation from 'rehype-citation';
import rehypeCodeCopy from './plugins/rehype/code-copy.mjs';
import rehypeReferencesAndFootnotes from './plugins/rehype/post-citation.mjs';
import remarkIgnoreCitationsInCode from './plugins/remark/ignore-citations-in-code.mjs';
import remarkUnwrapCitationLinks from './plugins/remark/unwrap-citation-links.mjs';
import remarkDirective from 'remark-directive';
import remarkOutputContainer from './plugins/remark/output-container.mjs';
import rehypeRestoreAtInCode from './plugins/rehype/restore-at-in-code.mjs';
import rehypeWrapTables from './plugins/rehype/wrap-tables.mjs';
import rehypeWrapOutput from './plugins/rehype/wrap-outputs.mjs';

// Built-in Shiki (dual themes) — no rehype-pretty-code

// Plugins moved to app/plugins/*


export default defineConfig({
	output: 'static',
  redirects: {
    '/blog/linear_attention/': '/blog/linear-attention/',
    '/blog/llm-parameter-computation/': '/blog/llm-resource-computation/#参数量计算',
    '/p/llm-parameter-computation/': '/blog/llm-resource-computation/#参数量计算',
    '/blog/llm-flops-computation/': '/blog/llm-resource-computation/#flops-计算',
    '/p/llm-flops-computation/': '/blog/llm-resource-computation/#flops-计算',
    '/blog/llm-memory-computation/': '/blog/llm-resource-computation/#训练显存计算',
    '/p/llm-memory-computation/': '/blog/llm-resource-computation/#训练显存计算',
    '/blog/train_inference_mistahch/': '/blog/train-inference-mismatch/',
    '/blog/tech_report/': '/blog/tech-reports-2026-q4/',
    '/blog/OPD/': '/blog/on-policy-distillation/',
    '/blog/FlashAttention/': '/blog/flash-attention/',
    '/blog/agenticRL/': '/blog/agentic-rl/',
    '/blog/LLaMA-series/': '/blog/llama/',
    '/blog/Qwen-series/': '/blog/qwen/',
    '/blog/deepseek-series/': '/blog/deepseek/',
    '/blog/qwen-vl-series/': '/blog/qwen-vl/',
    '/blog/reports/AliceAI-Foundation/': '/notes/tech-reports-2026-q4/',
    '/blog/reports/apex-agents/': '/notes/tech-reports-2026-q4/',
    '/blog/reports/beam/': '/notes/tech-reports-2026-q4/',
    '/blog/reports/fireflash/': '/notes/tech-reports-2026-q4/',
    '/blog/reports/intellect-3/': '/notes/tech-reports-2026-q4/',
    '/blog/reports/iquest-q1/': '/notes/tech-reports-2026-q4/',
    '/blog/reports/k2-horizon/': '/notes/tech-reports-2026-q4/',
    '/blog/reports/laguna/': '/notes/tech-reports-2026-q4/',
    '/blog/reports/macaron-v1-preview/': '/notes/tech-reports-2026-q4/',
    '/blog/reports/marin/': '/notes/tech-reports-2026-q4/',
    '/blog/reports/north-mini-code/': '/notes/tech-reports-2026-q4/',
    '/blog/reports/ornith-1-0/': '/notes/tech-reports-2026-q4/',
    '/blog/reports/ripple-65b/': '/notes/tech-reports-2026-q4/',
    '/blog/reports/rufus-air/': '/notes/tech-reports-2026-q4/',
    '/blog/reports/ultramarine-1-flash/': '/notes/tech-reports-2026-q4/',
  },
	site:"https://maosong.website",
  integrations: [
    mermaid({ theme: 'neutral', autoTheme: true }),
    mdx(),
    svelte(),
    generateLlmsTxt(),
    generateOgImages(),
    // Precompress output with Gzip only (Brotli disabled due to server module mismatch)
    compressor({ brotli: false, gzip: true, fileExtensions: ['.css', '.js', '.html', '.cjs', '.mjs', '.svg', '.txt'] }),
  ],
  devToolbar: {
    enabled: false
  },
  markdown: {
    shikiConfig: {
      themes: {
        light: 'github-light',
        dark: 'github-dark'
      },
      defaultColor: false,
      wrap: false,
      langAlias: {
        // Map MDX fences to TSX for better JSX tokenization
        mdx: 'tsx'
      }
    },
    remarkPlugins: [
      remarkUnwrapCitationLinks,
      remarkIgnoreCitationsInCode,
      remarkMath,
      [remarkFootnotes, { inlineNotes: true }],
      remarkDirective,
      remarkOutputContainer
    ],
    rehypePlugins: [
      rehypeSlug,
      [rehypeAutolinkHeadings, { behavior: 'wrap' }],
      [rehypeKatex, {
        trust: true,
      }],
      [rehypeCitation, {
        bibliography: 'src/content/bibliography.bib',
        linkCitations: true,
        csl: "apa",
        noCite: false,
        suppressBibliography: false,
      }],
      rehypeReferencesAndFootnotes,
      rehypeRestoreAtInCode,
      rehypeCodeCopy,
      rehypeWrapOutput,
      rehypeWrapTables
    ]
  }
});


