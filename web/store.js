// What the portal remembers, in the database of the browser (IndexedDB). A cookie holds 4 KB and travels to the server; this holds the files and stays here.
//   docs: one light record per document    files: the original    reads: every line that was read, to show the page again
const NAME = "many-ocr-portal", ALL = ["docs", "files", "reads"]; let db = null;
export let ready = false; export const on = () => { ready = true; };
const wait = r => new Promise((ok, no) => { r.onsuccess = () => ok(r.result); r.onerror = () => no(r.error); });
export async function open() {
  const r = indexedDB.open(NAME, 1); r.onupgradeneeded = () => { for (const s of ALL) r.result.createObjectStore(s, { keyPath: "id" }); }; db = await wait(r); db.onversionchange = () => db.close();
}
/** Everything in one go: either all of it is saved or none is */
function write(stores, f) { return new Promise((ok, no) => { const t = db.transaction(stores, "readwrite"); t.oncomplete = () => ok(); t.onerror = t.onabort = () => no(t.error); f(...stores.map(s => t.objectStore(s))); }); }
export const docs = () => wait(db.transaction("docs").objectStore("docs").getAll());
export const file = id => wait(db.transaction("files").objectStore("files").get(id)).then(r => r?.blob);
export const lines = id => wait(db.transaction("reads").objectStore("reads").get(id)).then(r => r?.pages);
export const add = (doc, blob) => write(["docs", "files"], (d, f) => { d.put(doc); f.put({ id: doc.id, blob }); });
/** Only if it is still there: it may have been deleted while it was being read */
export const save = (doc, pages) => write(["docs", "reads"], (d, r) => { const q = d.getKey(doc.id); q.onsuccess = () => { if (q.result === undefined) return; d.put(doc); if (pages) r.put({ id: doc.id, pages }); }; });
export const remove = ids => write(ALL, (...S) => { for (const s of S) for (const id of ids) s.delete(id); });
export const clear = () => write(ALL, (...S) => { for (const s of S) s.clear(); });
