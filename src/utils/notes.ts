export type NoteEntry = {
  slug: string;
  title: string;
  description: string;
  updatedDate: Date;
  updatedDateIso: string;
  topic?: string;
  url: string;
};

type RawNoteModule = {
  default: any;
  frontmatter?: Record<string, unknown>;
};

const noteGlob = import.meta.glob<RawNoteModule>(
  "../content/notes/*.{md,mdx}",
  { eager: true },
);

function parseUpdatedDate(raw: unknown): Date {
  if (raw instanceof Date && !Number.isNaN(raw.getTime())) {
    return raw;
  }
  if (typeof raw === "string" && raw.trim()) {
    const parsed = new Date(raw.trim());
    if (!Number.isNaN(parsed.getTime())) {
      return parsed;
    }
  }
  return new Date(0);
}

export function formatNoteDateIso(date: Date): string {
  if (Number.isNaN(date.getTime()) || date.getTime() === 0) return "";
  return date.toISOString().slice(0, 10);
}

export function noteHref(slug: string): string {
  return `/notes/${slug}/`;
}

export function getAllNotes(): NoteEntry[] {
  const entries: NoteEntry[] = [];

  for (const [path, mod] of Object.entries(noteGlob)) {
    const match = path.match(/notes\/([^/]+)\.(?:md|mdx)$/);
    if (!match) continue;
    const slug = match[1];
    const fm = mod?.frontmatter ?? {};
    if (fm.draft === true || fm.draft === "true") continue;

    const title =
      typeof fm.title === "string" && fm.title.trim() ? fm.title.trim() : slug;
    const description =
      typeof fm.description === "string" ? fm.description.trim() : "";
    const updatedDate = parseUpdatedDate(fm.updatedDate);
    const topic =
      typeof fm.topic === "string" && fm.topic.trim()
        ? fm.topic.trim()
        : undefined;

    entries.push({
      slug,
      title,
      description,
      updatedDate,
      updatedDateIso: formatNoteDateIso(updatedDate),
      topic,
      url: noteHref(slug),
    });
  }

  entries.sort((a, b) => {
    const diff = b.updatedDate.valueOf() - a.updatedDate.valueOf();
    if (diff !== 0) return diff;
    return a.title.localeCompare(b.title);
  });

  return entries;
}
