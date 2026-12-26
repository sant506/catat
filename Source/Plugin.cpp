#include <JuceHeader.h>
using namespace juce;
namespace D = juce::dsp;

enum { TUNE, COMP, DIST, CRUSH, EQ, WIDE, DELAY, REVERB, N };
static const char* ids[N]   = {"tune","comp","dist","crush","eq","wide","delay","reverb"};
static const char* names[N] = {"AUTO-TUNE","COMP","DIST","LOFI","AIR","WIDE","DELAY","REVERB"};
constexpr int A = 11;
static const char* artists[A] = {"ROMANCEPLANET","Joost","Playboi Carti","Sematary",
  "madk1d","BATO","\xd0\xa2\xd0\xb5\xd0\xbc\xd0\xbd\xd1\x8b\xd0\xb9 \xd0\xbf\xd1\x80\xd0\xb8\xd0\xbd\xd1\x86","tuborosho","nyan.mp3","shadowraze","zxcursed"};
// -100 = module off
static const float presets[A][N] = {
  {1.0f, .6f, .10f, -100, .8f,  .6f,  .25f, .25f},
  {.95f, .8f, .25f, -100, .7f,  .4f,  .20f, .15f},
  {.85f, .7f, .15f, -100, .6f,  .25f, .35f, .35f},
  {.50f, .9f, .85f, .45f, .35f, .3f,  .20f, .45f},
  {.90f, .75f,.20f, -100, .65f, .3f,  .15f, .15f},
  {.85f, .7f, .30f, -100, .55f, .35f, .25f, .25f},
  {.95f, .8f, .40f, .20f, .6f,  .4f,  .30f, .30f},
  {.80f, .85f,.50f, .25f, .7f,  .3f,  .15f, .15f},
  {1.0f, .7f, .15f, .15f, .9f,  .65f, .30f, .30f},
  {.90f, .75f,.35f, -100, .5f,  .4f,  .30f, .35f},
  {.85f, .8f, .45f, .15f, .45f, .5f,  .35f, .45f}};

struct Catat : AudioProcessor
{
    AudioProcessorValueTreeState state { *this, nullptr, "catat", layout() };
    std::vector<float> ring[2], det = std::vector<float>(4096, 0.0f), yin = std::vector<float>(2048, 0.0f);
    int pos = 0, dpos = 0, hop = 0, win = 1024;
    float phase = 0, target = 0, corr = 0, held[2] {}; int holdCount = 0;
    double sr = 44100;
    D::ProcessorDuplicator<D::IIR::Filter<float>, D::IIR::Coefficients<float>> hp, air;
    D::Compressor<float> comp;
    D::Chorus<float> chorus;
    D::Reverb reverb;
    D::DelayLine<float> delay { 400000 };

    Catat() : AudioProcessor(BusesProperties().withInput("In", AudioChannelSet::stereo())
                                              .withOutput("Out", AudioChannelSet::stereo())) {}

    static AudioProcessorValueTreeState::ParameterLayout layout()
    {
        AudioProcessorValueTreeState::ParameterLayout l;
        for (int i = 0; i < N; ++i) {
            String id = ids[i];
            l.add(std::make_unique<AudioParameterBool>(ParameterID{id + "On", 1}, String(names[i]) + " on", presets[0][i] > -99));
            NormalisableRange<float> r = NormalisableRange<float>(0, 1, .01f);
            l.add(std::make_unique<AudioParameterFloat>(ParameterID{id, 1}, names[i], r, jmax(0.0f, presets[0][i])));
        }
        l.add(std::make_unique<AudioParameterChoice>(ParameterID{"key", 1}, "Key",
              StringArray{"C","C#","D","D#","E","F","F#","G","G#","A","A#","B"}, 0));
        l.add(std::make_unique<AudioParameterChoice>(ParameterID{"scale", 1}, "Scale",
              StringArray{"Chromatic","Major","Minor"}, 2));
        return l;
    }

    void set(const String& id, float v) { auto* p = state.getParameter(id); p->setValueNotifyingHost(p->convertTo0to1(v)); }
    void applyArtist(int a)
    {
        for (int i = 0; i < N; ++i) {
            bool on = presets[a][i] > -99;
            set(String(ids[i]) + "On", on ? 1.0f : 0.0f);
            set(ids[i], on ? presets[a][i] : 0.0f);
        }
        state.state.setProperty("artist", a, nullptr);
    }
    float val(const char* id) const { return state.getRawParameterValue(id)->load(); }
    bool on(int i) const { return state.getRawParameterValue(String(ids[i]) + "On")->load() > .5f; }

    void prepareToPlay(double rate, int block) override
    {
        sr = rate; D::ProcessSpec s { rate, (uint32) block, 2 };
        win = (int) (rate * 0.03);
        for (auto& r : ring) r.assign((size_t) win * 2, 0.0f);
        pos = dpos = hop = holdCount = 0; phase = corr = target = 0;
        std::fill(det.begin(), det.end(), 0.0f);
        hp.prepare(s); air.prepare(s); comp.prepare(s); chorus.prepare(s); reverb.prepare(s); delay.prepare(s);
        hp.reset(); air.reset(); comp.reset(); chorus.reset(); reverb.reset(); delay.reset();
        setLatencySamples(win / 2);
    }
    void releaseResources() override {}
    bool isBusesLayoutSupported(const BusesLayout& b) const override
    { return b.getMainInputChannelSet() == AudioChannelSet::stereo() && b.getMainOutputChannelSet() == AudioChannelSet::stereo(); }

    // YIN pitch detector
    void detect()
    {
        int size = (int) det.size(), w = size / 2;
        int lo = (int) (sr / 800), hi = jmin((int) (sr / 70), (int) yin.size() - 1);
        float sum = 0; int best = -1;
        for (int t = 1; t <= hi; ++t) {
            float d = 0;
            for (int i = 0; i < w; ++i) {
                int a = (dpos + size - w - hi + i) % size;
                float x = det[(size_t) a] - det[(size_t) ((a + t) % size)];
                d += x * x;
            }
            sum += d;
            yin[(size_t) t] = sum > 0 ? d * t / sum : 1.0f;
        }
        for (int t = lo; t < hi; ++t)
            if (yin[(size_t) t] < 0.15f) {
                while (t + 1 < hi && yin[(size_t) t + 1] < yin[(size_t) t]) ++t;
                best = t; break;
            }
        if (best < 0) { target = 0; return; }
        float note = 69 + 12 * std::log2((float) sr / best / 440.0f);
        static const int masks[3] = {0xFFF, 0xAB5, 0x5AD};
        int key = (int) val("key"), mask = masks[(int) val("scale")];
        float nearest = note, dist = 100;
        for (int n = (int) note - 2; n <= (int) note + 3; ++n)
            if ((mask >> ((n - key + 120) % 12)) & 1)
                if (std::abs(n - note) < dist) { dist = std::abs(n - note); nearest = (float) n; }
        target = nearest - note;
    }

    float tap(int ch, float d) const
    {
        int size = (int) ring[ch].size();
        float r = (float) pos - d; if (r < 0) r += size;
        int i = (int) r; float f = r - i;
        return ring[ch][(size_t) (i % size)] * (1 - f) + ring[ch][(size_t) ((i + 1) % size)] * f;
    }

    void processBlock(AudioBuffer<float>& buf, MidiBuffer&) override
    {
        ScopedNoDenormals nd;
        float* c[2] = { buf.getWritePointer(0), buf.getWritePointer(1) };
        const int n = buf.getNumSamples();
        D::AudioBlock<float> block(buf); D::ProcessContextReplacing<float> ctx(block);

        *hp.state = D::IIR::ArrayCoefficients<float>::makeHighPass(sr, 90.0f);
        hp.process(ctx);

        // tune + transpose (two crossfaded delay taps)
        const bool tune = on(TUNE);
        for (int s = 0; s < n; ++s) {
            det[(size_t) dpos] = 0.5f * (c[0][s] + c[1][s]);
            dpos = (dpos + 1) % (int) det.size();
            if (++hop >= 512) { hop = 0; if (tune) detect(); }
            float speed = tune ? val("tune") : 0.0f;
            float k = 1.0f - std::exp(-1.0f / (float) (sr * (0.002 + 0.2 * (1 - speed))));
            corr += k * ((tune ? target : 0.0f) - corr);
            float semis = corr;
            phase += (1.0f - std::pow(2.0f, semis / 12.0f)) / win;
            phase -= std::floor(phase);
            float g = std::pow(std::sin(MathConstants<float>::pi * phase), 2.0f);
            for (int ch = 0; ch < 2; ++ch) {
                ring[ch][(size_t) pos] = c[ch][s];
                c[ch][s] = tune
                    ? g * tap(ch, phase * win) + (1 - g) * tap(ch, std::fmod(phase + .5f, 1.0f) * win)
                    : tap(ch, win * .5f);
            }
            pos = (pos + 1) % (int) ring[0].size();
        }

        if (on(COMP)) {
            float a = val("comp");
            comp.setThreshold(-10 - 25 * a); comp.setRatio(2 + 8 * a);
            comp.setAttack(3); comp.setRelease(80);
            comp.process(ctx);
            buf.applyGain(Decibels::decibelsToGain(10 * a));
        }
        const bool dist = on(DIST), crush = on(CRUSH);
        const float drive = 1 + 30 * val("dist") * val("dist");
        const int hold = 1 + (int) (val("crush") * 8 * sr / 44100);
        const float steps = std::pow(2.0f, 12 - 7 * val("crush"));
        for (int s = 0; s < n; ++s) {
            bool grab = holdCount == 0;
            holdCount = (holdCount + 1) % jmax(1, hold);
            for (int ch = 0; ch < 2; ++ch) {
                float x = c[ch][s];
                if (dist)  x = std::tanh(x * drive) / std::pow(drive, 0.45f);
                if (crush) { if (grab) held[ch] = std::round(x * steps) / steps; x = held[ch]; }
                c[ch][s] = x;
            }
        }
        if (on(EQ)) {
            *air.state = D::IIR::ArrayCoefficients<float>::makeHighShelf(sr, 6500.0f, 0.7f, Decibels::decibelsToGain(10 * val("eq")));
            air.process(ctx);
        }
        if (on(WIDE)) {
            chorus.setRate(0.6f); chorus.setDepth(0.15f); chorus.setCentreDelay(12);
            chorus.setFeedback(0); chorus.setMix(0.6f * val("wide"));
            chorus.process(ctx);
        }
        if (on(DELAY)) {
            double bpm = 140;
            if (auto* ph = getPlayHead())
                if (auto p = ph->getPosition()) bpm = p->getBpm().orFallback(140.0);
            delay.setDelay((float) jmin(sr * 30.0 / jmax(40.0, bpm), 399999.0));
            float mix = val("delay");
            for (int s = 0; s < n; ++s)
                for (int ch = 0; ch < 2; ++ch) {
                    float d = delay.popSample(ch);
                    delay.pushSample(ch, c[ch][s] + d * 0.35f);
                    c[ch][s] += d * mix;
                }
        }
        if (on(REVERB)) {
            Reverb::Parameters p; float a = val("reverb");
            p.roomSize = 0.4f + 0.5f * a; p.wetLevel = 0.35f * a; p.dryLevel = 0.7f; p.width = 1;
            reverb.setParameters(p); reverb.process(ctx);
        }
        for (int ch = 0; ch < 2; ++ch)
            FloatVectorOperations::clip(c[ch], c[ch], -0.98f, 0.98f, n);
    }

    AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const String getName() const override { return "catat"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 4; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const String getProgramName(int) override { return {}; }
    void changeProgramName(int, const String&) override {}
    void getStateInformation(MemoryBlock& m) override { if (auto x = state.copyState().createXml()) copyXmlToBinary(*x, m); }
    void setStateInformation(const void* d, int s) override
    { if (auto x = getXmlFromBinary(d, s)) state.replaceState(ValueTree::fromXml(*x)); }
};

struct Editor : AudioProcessorEditor
{
    Catat& p;
    TextButton artist[A];
    ToggleButton power[N];
    Slider knob[N];
    ComboBox key, scale;
    std::unique_ptr<AudioProcessorValueTreeState::SliderAttachment> sa[N];
    // header art is drawn in code
    std::unique_ptr<AudioProcessorValueTreeState::ButtonAttachment> ba[N];
    std::unique_ptr<AudioProcessorValueTreeState::ComboBoxAttachment> ka, sca;
    const Colour accent { 0xffff3d7f };

    Editor(Catat& o) : AudioProcessorEditor(o), p(o)
    {
        for (int a = 0; a < A; ++a) {
            addAndMakeVisible(artist[a]);
            artist[a].setButtonText(String::fromUTF8(artists[a]));
            artist[a].setColour(TextButton::buttonOnColourId, accent);
            artist[a].onClick = [this, a] { p.applyArtist(a); mark(); };
        }
        for (int i = 0; i < N; ++i) {
            addAndMakeVisible(power[i]); addAndMakeVisible(knob[i]);
            power[i].setButtonText(names[i]);
            power[i].onStateChange = [this, i] { knob[i].setAlpha(power[i].getToggleState() ? 1.0f : 0.25f); repaint(); };
            knob[i].setSliderStyle(Slider::RotaryVerticalDrag);
            knob[i].setTextBoxStyle(Slider::TextBoxBelow, false, 60, 18);
            knob[i].setColour(Slider::rotarySliderFillColourId, accent);
            sa[i] = std::make_unique<AudioProcessorValueTreeState::SliderAttachment>(p.state, ids[i], knob[i]);
            ba[i] = std::make_unique<AudioProcessorValueTreeState::ButtonAttachment>(p.state, String(ids[i]) + "On", power[i]);
        }
        addAndMakeVisible(key); addAndMakeVisible(scale);
        key.addItemList({"C","C#","D","D#","E","F","F#","G","G#","A","A#","B"}, 1);
        scale.addItemList({"Chromatic","Major","Minor"}, 1);
        ka  = std::make_unique<AudioProcessorValueTreeState::ComboBoxAttachment>(p.state, "key", key);
        sca = std::make_unique<AudioProcessorValueTreeState::ComboBoxAttachment>(p.state, "scale", scale);
        mark(); setSize(940, 530);
    }
    void mark()
    {
        int cur = p.state.state.getProperty("artist", 0);
        for (int a = 0; a < A; ++a) artist[a].setToggleState(a == cur, dontSendNotification);
    }
    Rectangle<int> card(int i) const { return { 14 + i * 116, 310, 100, 170 }; }
    static void tri(Graphics& g, float x1, float y1, float x2, float y2, float x3, float y3)
    { Path t; t.addTriangle(x1, y1, x2, y2, x3, y3); g.fillPath(t); }
    void drawCat(Graphics& g)
    {
        Rectangle<float> f(385, 8, 170, 190);
        g.setGradientFill(ColourGradient(accent, f.getX(), f.getY(), Colour(0xff5ce1ff), f.getRight(), f.getBottom(), false));
        g.fillRoundedRectangle(f, 14);
        g.setColour(Colour(0xffffd6e8)); g.fillRoundedRectangle(f.reduced(6).withTrimmedBottom(22), 10);
        const Colour black(0xff17131c);
        g.setColour(black);
        g.fillEllipse(425, 120, 90, 90 - 40);                    // body
        tri(g, 420, 75, 424, 25, 462, 52); tri(g, 520, 75, 516, 25, 478, 52);
        g.fillEllipse(415, 42, 110, 96);                         // head
        g.setColour(accent);
        tri(g, 428, 55, 429, 36, 446, 49); tri(g, 512, 55, 511, 36, 494, 49);
        for (float x : { 436.0f, 478.0f }) {                     // eyes
            g.setColour(Colour(0xffffe66d)); g.fillEllipse(x, 74, 26, 30);
            g.setColour(black);              g.fillEllipse(x + 6, 78, 15, 23);
            g.setColour(Colours::white);     g.fillEllipse(x + 8, 80, 7, 7); g.fillEllipse(x + 16, 93, 3, 3);
        }
        g.setColour(accent);
        tri(g, 465, 106, 475, 106, 470, 112);                    // nose
        g.setColour(accent.withAlpha(0.45f)); g.fillEllipse(424, 105, 16, 9); g.fillEllipse(500, 105, 16, 9);
        g.setColour(Colours::white.withAlpha(0.8f));
        for (int i = -1; i <= 1; ++i) {                          // whiskers
            g.drawLine(432, 112 + i * 4.0f, 400, 112 + i * 10.0f, 1.2f);
            g.drawLine(508, 112 + i * 4.0f, 540, 112 + i * 10.0f, 1.2f);
        }
        g.setFont(Font(FontOptions(13.0f, Font::bold)));
        g.drawText("catat cat  #001", 385, 174, 170, 20, Justification::centred);
    }
    void paint(Graphics& g) override
    {
        g.setGradientFill(ColourGradient(Colour(0xff241a33), 0, 0, Colour(0xff0b0a10), 0, 530, false));
        g.fillAll();
        Random r(7);
        for (int i = 0; i < 90; ++i) {
            g.setColour(Colours::white.withAlpha(r.nextFloat() * 0.5f));
            float d = 1 + r.nextFloat() * 2; g.fillEllipse(r.nextFloat() * 940, r.nextFloat() * 530, d, d);
        }
        g.setColour(accent); g.setFont(Font(FontOptions(48.0f, Font::bold)));
        g.drawText("catat", 20, 50, 250, 56, Justification::centredLeft);
        g.setColour(Colours::white.withAlpha(0.6f)); g.setFont(Font(FontOptions(14.0f)));
        g.drawText("VOCAL CHAIN", 22, 106, 250, 20, Justification::centredLeft);
        for (int i = 0; i < 40; ++i) {                           // decorative wave
            float h = 8 + 40 * std::abs(std::sin(i * 0.45f) * std::cos(i * 0.17f));
            g.setColour(accent.interpolatedWith(Colour(0xff5ce1ff), i / 40.0f));
            g.fillRoundedRectangle(630 + i * 7.0f, 95 - h / 2, 4, h, 2);
        }
        drawCat(g);
        for (int i = 0; i < N; ++i) {
            auto c = card(i).toFloat(); bool lit = power[i].getToggleState();
            if (lit) { g.setColour(accent.withAlpha(0.18f)); g.fillRoundedRectangle(c.expanded(4), 13); }
            g.setGradientFill(ColourGradient(Colour(0xff302840), 0, c.getY(), Colour(0xff17131f), 0, c.getBottom(), false));
            g.fillRoundedRectangle(c, 10);
            g.setColour(lit ? accent : Colours::darkgrey); g.drawRoundedRectangle(c, 10, 1.5f);
            g.fillEllipse(c.getCentreX() - 4, c.getBottom() - 18, 8, 8);   // LED
            g.setColour(Colours::white.withAlpha(0.45f)); g.setFont(Font(FontOptions(11.0f)));
            g.drawText(String(i + 1).paddedLeft('0', 2), card(i).translated(0, -18).withHeight(14), Justification::centred);
            if (i < N - 1) { g.setColour(accent); g.drawArrow({ c.getRight() + 2, 395.0f, c.getRight() + 15, 395.0f }, 2, 8, 6); }
        }
    }
    void resized() override
    {
        for (int a = 0; a < A; ++a) artist[a].setBounds(a < 6 ? 14 + a * 153 : 90 + (a - 6) * 153, a < 6 ? 208 : 248, 147, 34);
        for (int i = 0; i < N; ++i) {
            auto r = card(i).reduced(4);
            power[i].setBounds(r.removeFromTop(28));
            knob[i].setBounds(r.withTrimmedBottom(18));
        }
        key.setBounds(14, 494, 80, 26); scale.setBounds(104, 494, 130, 26);
    }
};

AudioProcessorEditor* Catat::createEditor() { return new Editor(*this); }
AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Catat(); }
