use super::protocol::LoadedInfo;
use flate2::read::GzDecoder;
use std::io::Read;
use std::path::Path;
use transcribe_cpp::{Capabilities, RunOptions, TimestampKind, Transcript};

const VAD_GZ: &[u8] = include_bytes!("silero_vad.onnx.gz");

pub struct Engine {
    models: tinyasr::Models,
}

pub fn is_model(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.ends_with(".tzf") || name.ends_with(".tzf.gz"))
}

fn gunzip_if_needed(bytes: Vec<u8>) -> std::io::Result<Vec<u8>> {
    if !bytes.starts_with(&[0x1f, 0x8b]) {
        return Ok(bytes);
    }
    let mut out = Vec::new();
    GzDecoder::new(bytes.as_slice()).read_to_end(&mut out)?;
    Ok(out)
}

fn threads() -> usize {
    #[cfg(target_os = "macos")]
    {
        let mut n: i32 = 0;
        let mut len = std::mem::size_of::<i32>();
        let ok = unsafe {
            libc::sysctlbyname(
                c"hw.perflevel0.physicalcpu".as_ptr(),
                (&mut n as *mut i32).cast(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        } == 0;
        if ok && n > 0 {
            return n as usize;
        }
    }
    std::thread::available_parallelism().map_or(1, |n| n.get().min(4))
}

pub fn load(path: &Path) -> Result<(Engine, LoadedInfo), String> {
    let read = |what: &str, bytes: std::io::Result<Vec<u8>>| {
        bytes
            .and_then(gunzip_if_needed)
            .map_err(|e| format!("Failed to read {what}: {e}"))
    };
    let asr = read("tinyasr model", std::fs::read(path))?;
    let vad = read("Silero VAD", Ok(VAD_GZ.to_vec()))?;
    let mut models = tinyasr::Models::load(tinyasr::Files {
        asr: &asr,
        vad: &vad,
    })
    .map_err(|e| format!("Failed to load model: {e}"))?;
    models.set_threads(threads());
    let languages = models.langs().iter().map(|l| l.to_string()).collect();
    let variant = path
        .file_name()
        .and_then(|name| name.to_str())
        .map(|name| {
            name.trim_end_matches(".gz")
                .trim_end_matches(".tzf")
                .to_string()
        })
        .unwrap_or_default();
    let info = LoadedInfo {
        arch: "tinyasr".to_string(),
        variant,
        backend: "CPU".to_string(),
        device: "CPU".to_string(),
        device_uuid: None,
        on_gpu: false,
        capabilities: Capabilities {
            native_sample_rate: tinyasr::SAMPLE_RATE as i32,
            languages,
            translate_target_languages: Vec::new(),
            max_timestamp_kind: TimestampKind::Word,
            supports_language_detect: false,
            supports_translate: false,
            supports_streaming: false,
            supports_spec_decode: false,
            max_audio_ms: 0,
        },
        supports_initial_prompt: false,
        supports_long_form: true,
        supports_vocabulary: false,
    };
    Ok((Engine { models }, info))
}

impl Engine {
    pub fn run(&self, pcm: &[f32], options: &RunOptions) -> Transcript {
        let langs: Vec<&str> = options
            .language
            .as_deref()
            .filter(|language| *language != "auto")
            .into_iter()
            .collect();
        let mut transcription =
            tinyasr::Transcription::new(&self.models, pcm, &langs, tinyasr::DEFAULT_BEAM);
        let text = join_words(transcription.by_ref().flatten());
        let language = langs.is_empty().then(|| transcription.lang().to_string());
        Transcript {
            raw_text: text.clone(),
            text,
            language,
            ..Default::default()
        }
    }
}

fn join_words(words: impl IntoIterator<Item = tinyasr::Word>) -> String {
    let mut text = String::new();
    for word in words {
        if !text.is_empty() && !word.join {
            text.push(' ');
        }
        text.push_str(&word.text);
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(text: &str, join: bool) -> tinyasr::Word {
        tinyasr::Word {
            text: text.to_string(),
            start: 0.0,
            end: 0.0,
            join,
        }
    }

    #[test]
    fn joins_words_with_spaces_except_joined_units() {
        let words = [word("Привіт,", false), word("сві", false), word("т.", true)];
        assert_eq!(join_words(words), "Привіт, світ.");
    }

    #[test]
    fn recognizes_tzf_files_only() {
        assert!(is_model(Path::new("/m/tinyasr-en-ru-uk.tzf.gz")));
        assert!(is_model(Path::new("/m/en-ru-uk.tzf")));
        assert!(!is_model(Path::new("/m/ggml-small.bin")));
    }

    #[test]
    fn bundled_vad_unzips() {
        let vad = gunzip_if_needed(VAD_GZ.to_vec()).unwrap();
        assert_eq!(vad.len(), 2_204_103);
    }

    #[test]
    fn transcribes_real_speech_when_model_is_given() {
        let (Ok(model), Ok(wav)) = (
            std::env::var("TINYASR_TEST_MODEL"),
            std::env::var("TINYASR_TEST_WAV"),
        ) else {
            return;
        };
        let (engine, info) = load(Path::new(&model)).unwrap();
        assert!(info.capabilities.languages.iter().any(|l| l == "uk"));
        let pcm: Vec<f32> = hound::WavReader::open(wav)
            .unwrap()
            .into_samples::<i16>()
            .map(|s| s.unwrap() as f32 / 32768.0)
            .collect();
        let fixed = engine.run(
            &pcm,
            &RunOptions {
                language: Some("uk".to_string()),
                ..Default::default()
            },
        );
        eprintln!("uk: {:?}", fixed.text);
        assert!(fixed.text.contains("Сьогодні"));
        assert_eq!(fixed.language, None);
    }
}
