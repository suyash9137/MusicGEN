"""Upload -> preprocess -> train -> checkpoint -> generate -> MIDI export -> database."""
import shutil, tempfile, os
os.environ["DATA_DIR"] = tempfile.mkdtemp()
import pretty_midi
import db, music

src = music.UPLOADS / "sample.mid"
shutil.copy("samples/sample.mid", src)
events = music.extract(src)
ckpt, losses = music.train([events], epochs=10)
assert losses[-1] < losses[0]
music.save_model(ckpt, music.MODELS / "t.pt")
new = music.generate(music.load_model(music.MODELS / "t.pt"), 48, 0.9, seed=1)
out = music.OUTPUTS / "t.mid"
music.to_midi(new, out)
assert len(pretty_midi.PrettyMIDI(str(out)).instruments[0].notes) == 48
assert music.to_wav(out)[:4] == b"RIFF"
before = db.count()
db.add(title="e2e", path=str(out), model="t.pt", length=48, temperature=0.9, tempo=110)
row = db.recent(1)[0]
assert db.count() == before + 1 and row.title == "e2e"
with db.Session(db.engine()) as s:
    s.delete(s.get(db.Composition, row.id)); s.commit()
db.engine().dispose()
shutil.rmtree(os.environ["DATA_DIR"], ignore_errors=True)
print(f"PASS: loss {losses[0]:.2f} -> {losses[-1]:.2f}")
