//! Pinned training-only split temporal normalization. Query names in the
//! reference retain "completed_5m" labels; V5o supplies its shared query clock.

#[derive(Clone, Copy)]
pub(crate) struct Normalization(pub f64, pub f64);

impl Normalization {
    pub(crate) fn scale(self, value: f64) -> f64 {
        ((1.0 + 1e-5 + value).ln() - self.0) / self.1
    }
}

pub(crate) const DAY_SPAN: Normalization = Normalization(2.7196546349702193, 2.1872601827340588);
pub(crate) const CARD_GAP: Normalization = Normalization(10.40545829721506, 4.631546332432942);
pub(crate) const CARD_SPAN: Normalization = Normalization(12.43601190041921, 4.89105512227614);
pub(crate) const PRESTUDY: Normalization = Normalization(10.779474121716353, 7.443132846060544);
pub(crate) const QUERY: [Normalization; 7] = [
    Normalization(10.372659283576848, 4.879214473821364),
    Normalization(0.8073000566921588, 2.7446617378541958),
    Normalization(0.25484353092828105, 1.522977433444972),
    Normalization(0.18731191412553322, 1.2868586052024495),
    Normalization(2.843336167936419, 0.9414109887835469),
    Normalization(3.7591990015197663, 1.1217976039595654),
    Normalization(4.2793385318247275, 1.2175618002075252),
];
pub(crate) const ANSWER: [Normalization; 7] = [
    Normalization(9.5744578250455, 5.062502328722575),
    Normalization(1.3479174894512487, 2.827249751760017),
    Normalization(0.6450000622649555, 1.8216237797721933),
    Normalization(0.5293748476980008, 1.612484814667997),
    Normalization(2.8135053378099215, 0.9465476632762618),
    Normalization(3.740492294282828, 1.1177511630177754),
    Normalization(4.271574619498729, 1.2129952487130224),
];

pub(crate) fn verify_reference(value: &serde_json::Value) -> anyhow::Result<()> {
    let norm = &value["normalization"];
    let shared = [
        ("sum_elapsed_days_since_first_review", DAY_SPAN),
        ("exact_finish_to_start_seconds", CARD_GAP),
        ("exact_first_finish_to_current_start_seconds", CARD_SPAN),
        ("prestudy_delay_seconds", PRESTUDY),
    ];
    let query_names = [
        "query_note_gap_seconds_completed_5m",
        "query_deck_gap_seconds_completed_5m",
        "query_preset_gap_seconds_completed_5m",
        "query_user_gap_seconds_completed_5m",
        "query_activity_5_minutes_completed_5m_clock",
        "query_activity_30_minutes_completed_5m_clock",
        "query_activity_2_hours_completed_5m_clock",
    ];
    let answer_names = [
        "answer_note_gap_seconds_exact",
        "answer_deck_gap_seconds_exact",
        "answer_preset_gap_seconds_exact",
        "answer_user_gap_seconds_exact",
        "answer_activity_5_minutes_exact",
        "answer_activity_30_minutes_exact",
        "answer_activity_2_hours_exact",
    ];
    for (name, expected) in shared
        .into_iter()
        .chain(query_names.into_iter().zip(QUERY))
        .chain(answer_names.into_iter().zip(ANSWER))
    {
        if norm[format!("{name}_mean")].as_f64() != Some(expected.0)
            || norm[format!("{name}_std")].as_f64() != Some(expected.1)
            || norm[format!("{name}_transform")].as_str() != Some("log(1 + 1e-5 + value)")
        {
            anyhow::bail!("V5o normalization differs from pinned reference: {name}");
        }
    }
    Ok(())
}
