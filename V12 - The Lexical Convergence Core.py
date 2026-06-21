# ===================================================================
# V12.0: Lexical Convergence Core (The Language Bridge)
# الرؤية: اللغة هي نقطة التقاء الذات بالموضوع.
# الآلية: تجربة داخلية (توليد رموز) + تأكيد خارجي (تواصل) + عزل اجتماعي.
# ===================================================================

import random
import math
import numpy as np
from typing import List, Dict, Tuple, Any, Optional, Set
from dataclasses import dataclass, field
from collections import defaultdict

# ===================================================================
# 1. تعريف الرمز الدلالي (Semantic Token)
# ===================================================================

@dataclass
class SemanticToken:
    """رمز لغوي داخلي يحمل دلالة ومعنى."""
    name: str  # اسم الرمز (مثل "أحمر")
    vector: List[float]  # متجه دلالي (يمثل المعنى في فضاء دلالي)
    
    # تاريخ الرمز: من أين جاء؟
    source: str = "internal"  # "internal" أو "external" أو "social"
    
    # عدد المصادر التي أكدت هذا الرمز (للتوافق الاجتماعي)
    confirmation_count: int = 0
    
    # هل الرمز مقبول رسمياً؟
    is_official: bool = False
    
    def distance_to(self, other: 'SemanticToken') -> float:
        """المسافة الدلالية بين رمزين (تشابه المعنى)."""
        v1 = np.array(self.vector)
        v2 = np.array(other.vector)
        return np.linalg.norm(v1 - v2)
    
    def similarity_to(self, other: 'SemanticToken') -> float:
        """التشابه الدلالي (1 = متطابق، 0 = مختلف تماماً)."""
        return 1.0 / (1.0 + self.distance_to(other))

# ===================================================================
# 2. الوكيل اللغوي (Agent with Language)
# ===================================================================

@dataclass
class LinguisticAgent:
    """وكيل يمتلك قاموساً داخلياً وشبكة دلالية، ويتواصل مع الآخرين."""
    id: int
    x: float
    y: float
    energy: float = 100.0
    
    # ---------- القاموس الداخلي (الرموز التي يعرفها) ----------
    lexicon: List[SemanticToken] = field(default_factory=list)
    
    # ---------- الشبكة الدلالية (العلاقات بين الرموز) ----------
    # semantic_map: Dict[tuple, float] = field(default_factory=dict)
    # العلاقة بين رمزين: (token_a, token_b) -> weight (قوة الارتباط)
    semantic_map: Dict[Tuple[str, str], float] = field(default_factory=dict)
    
    # ---------- الذاكرة المؤقتة (للرموز الجديدة قيد الاختبار) ----------
    pending_tokens: List[SemanticToken] = field(default_factory=list)
    
    # ---------- معرفة النظام بالعالم (التجربة الحسية) ----------
    # نستخدم تدرجاً لونياً مبسطاً (مثل: أحمر، أزرق، أخضر) كمدخلات حسية
    sensory_history: List[Dict] = field(default_factory=list)
    
    # معاملات التعلم
    learning_rate: float = 0.1
    social_threshold: int = 3  # عدد المصادر المطلوبة لتثبيت رمز
    
    vx: float = 0.0
    vy: float = 0.0
    alive: bool = True
    
    # ---------- حالة الوعي اللغوي ----------
    lexical_coherence: float = 0.0  # مقياس تماسك النظام اللغوي
    is_converged: bool = False  # هل وصلت الذات إلى الموضوع عبر اللغة؟
    
    def add_token(self, token: SemanticToken) -> None:
        """إضافة رمز إلى القاموس (مع التحقق من التكرار)."""
        for existing in self.lexicon:
            if existing.name == token.name:
                # إذا كان الرمز موجوداً بالفعل، نزيد عدد التأكيدات
                existing.confirmation_count += 1
                if existing.confirmation_count >= self.social_threshold:
                    existing.is_official = True
                return
        # رمز جديد
        self.lexicon.append(token)
        # إضافة علاقات مع الرموز الموجودة (شبكة دلالية)
        for existing in self.lexicon:
            if existing.name != token.name:
                # التشابه الدلالي يحدد قوة العلاقة
                similarity = token.similarity_to(existing)
                self.semantic_map[(token.name, existing.name)] = similarity
                self.semantic_map[(existing.name, token.name)] = similarity
    
    def get_sensory_input(self, world: 'LexicalWorld') -> Dict:
        """الحصول على المدخلات الحسية من العالم (طيف لوني/موارد)."""
        return world.get_sensory_at(self.x, self.y)
    
    def encode_sensory(self, sensory_input: Dict) -> Optional[SemanticToken]:
        """
        تحويل المدخلات الحسية إلى رمز لغوي (تمثيل).
        إذا لم يجد رمزاً مناسباً، يخلق رمزاً جديداً (التجربة الداخلية).
        """
        # إذا كان لدينا رمز مطابق تماماً، استخدمه
        best_match = None
        best_similarity = 0.0
        
        for token in self.lexicon:
            # نحسب التشابه بين المتجه الحسي والمتجه الدلالي للرمز
            # نبسطها: نعتبر أن المدخلات الحسية هي متجه (نفس أبعاد الرموز)
            sensory_vector = np.array([
                sensory_input.get('red', 0.5),
                sensory_input.get('green', 0.5),
                sensory_input.get('blue', 0.5)
            ])
            token_vector = np.array(token.vector)
            sim = 1.0 / (1.0 + np.linalg.norm(sensory_vector - token_vector))
            if sim > best_similarity:
                best_similarity = sim
                best_match = token
        
        # إذا كان التشابه عالياً، استخدم الرمز الموجود
        if best_similarity > 0.7:
            return best_match
        
        # وإلا، أنشئ رمزاً جديداً (التجربة الداخلية)
        new_token = SemanticToken(
            name=f"token_{len(self.lexicon)}_{random.randint(1000, 9999)}",
            vector=[sensory_input.get('red', 0.5), 
                    sensory_input.get('green', 0.5), 
                    sensory_input.get('blue', 0.5)],
            source="internal",
            confirmation_count=1
        )
        self.pending_tokens.append(new_token)
        return new_token
    
    def communicate(self, other: 'LinguisticAgent') -> None:
        """
        التواصل بين وكيلين: تبادل الرموز الجديدة (البحث عن مصادر خارجية).
        """
        if not self.alive or not other.alive:
            return
        
        # تبادل الرموز المعلقة (الجديدة)
        for token in self.pending_tokens:
            # هل لدى الآخر رمز مشابه؟
            for other_token in other.lexicon:
                if token.similarity_to(other_token) > 0.8:
                    # تأكيد خارجي: يزيد عدد المصادر
                    token.confirmation_count += 1
                    if token.confirmation_count >= self.social_threshold:
                        token.is_official = True
                        # نقله من المعلق إلى القاموس الرسمي
                        self.add_token(token)
                        self.pending_tokens.remove(token)
                        break
        
        # تبادل الرموز الرسمية (تعلم من الآخرين)
        for token in other.lexicon:
            if token.is_official:
                # إذا كان الرمز رسمياً عند الآخر، نقبله كمرجع
                for my_token in self.lexicon:
                    if my_token.name == token.name:
                        break
                else:
                    # رمز جديد من مصدر خارجي
                    new_token = SemanticToken(
                        name=token.name,
                        vector=token.vector.copy(),
                        source="external",
                        confirmation_count=1
                    )
                    self.pending_tokens.append(new_token)
    
    def update_lexical_coherence(self) -> float:
        """
        حساب معامل التماسك اللغوي:
        = (عدد الرموز الرسمية المستخدمة) × (متوسط قوة العلاقات) / (عدد الرموز المهملة)
        """
        official_tokens = [t for t in self.lexicon if t.is_official]
        if not official_tokens:
            self.lexical_coherence = 0.0
            return 0.0
        
        # متوسط قوة العلاقات بين الرموز الرسمية
        total_weight = 0.0
        count = 0
        for (a, b), weight in self.semantic_map.items():
            if a in [t.name for t in official_tokens] and b in [t.name for t in official_tokens]:
                total_weight += weight
                count += 1
        
        avg_weight = total_weight / count if count > 0 else 0.0
        
        # عدد الرموز المهملة (غير الرسمية)
        ignored = len([t for t in self.lexicon if not t.is_official])
        ignored = max(1, ignored)  # لتجنب القسمة على صفر
        
        self.lexical_coherence = (len(official_tokens) * avg_weight) / ignored
        return self.lexical_coherence
    
    def search_external(self, world: 'LexicalWorld') -> None:
        """
        البحث عن مصادر خارجية للرموز (محاكاة البحث على الإنترنت).
        نبحث في قاموس العالم العام.
        """
        for token in self.pending_tokens:
            # هل يوجد هذا الرمز في القاموس العام؟
            if token.name in world.global_lexicon:
                global_token = world.global_lexicon[token.name]
                if token.similarity_to(global_token) > 0.8:
                    token.confirmation_count += 1
                    if token.confirmation_count >= self.social_threshold:
                        token.is_official = True
                        self.add_token(token)
                        self.pending_tokens.remove(token)
    
    def step(self, world: 'LexicalWorld') -> None:
        """
        خطوة واحدة للوكيل: استشعار، تمثيل، حركة، تواصل.
        """
        if not self.alive:
            return
        
        # 1. الاستشعار
        sensory = self.get_sensory_input(world)
        
        # 2. التمثيل اللغوي (تحويل الحس إلى رمز)
        token = self.encode_sensory(sensory)
        if token and token not in self.lexicon and token not in self.pending_tokens:
            # رمز جديد، أضفه للمعلق
            self.pending_tokens.append(token)
        
        # 3. استهلاك الطاقة
        self.energy -= 0.15
        
        # 4. الحصول على الطاقة من البيئة
        resource = world.get_resource_at(self.x, self.y)
        self.energy += resource * 0.03
        
        # 5. الحركة (تجاه موارد أكثر)
        gx, gy = world.get_gradient_at(self.x, self.y)
        self.vx += gx * 0.1
        self.vy += gy * 0.1
        self.vx *= 0.95
        self.vy *= 0.95
        self.x += self.vx
        self.y += self.vy
        self.x = self.x % world.width
        self.y = self.y % world.height
        
        # 6. الموت
        if self.energy <= 0:
            self.alive = False
            world.particles.remove(self)
        
        # 7. تحديث معامل التماسك اللغوي
        self.update_lexical_coherence()
        
        # 8. التحقق من الالتقاء (هل الذات التقت بالموضوع عبر اللغة؟)
        if self.lexical_coherence > 2.0 and len([t for t in self.lexicon if t.is_official]) > 3:
            self.is_converged = True
        else:
            self.is_converged = False
    
    def reproduce(self, child_id: int) -> 'LinguisticAgent':
        """إنجاب وكيل جديد يرث القاموس والشبكة الدلالية."""
        child = LinguisticAgent(
            id=child_id,
            x=self.x + random.uniform(-1, 1),
            y=self.y + random.uniform(-1, 1),
            energy=self.energy * 0.4
        )
        # يرث الرموز الرسمية
        for token in self.lexicon:
            if token.is_official:
                child.lexicon.append(SemanticToken(
                    name=token.name,
                    vector=token.vector.copy(),
                    source=token.source,
                    confirmation_count=token.confirmation_count,
                    is_official=True
                ))
        # يرث العلاقات
        for (a, b), weight in self.semantic_map.items():
            child.semantic_map[(a, b)] = weight
        
        child.x = child.x % 80
        child.y = child.y % 80
        return child

# ===================================================================
# 3. العالم اللغوي (مع قاموس عام وآلية عزل اجتماعي)
# ===================================================================

class LexicalWorld:
    def __init__(self, width: float = 80.0, height: float = 80.0):
        self.width = width
        self.height = height
        self.particles: List[LinguisticAgent] = []
        
        # العالم الفيزيائي (موارد)
        self.resource_field = self.generate_resource_field()
        
        # القاموس العالمي (اللغة الرسمية للمجتمع)
        self.global_lexicon: Dict[str, SemanticToken] = {}
        
        # تاريخ المحاكاة
        self.history = []
        self.step_counter = 0
        self.token_counter = 0
    
    def generate_resource_field(self) -> List[List[float]]:
        """توليد حقل موارد مع تموجات لونية بسيطة."""
        field = []
        for i in range(int(self.width)):
            row = []
            for j in range(int(self.height)):
                val = 1.0 + 0.5 * math.sin(i / 10.0) * math.cos(j / 12.0)
                row.append(max(0.1, val))
            field.append(row)
        return field
    
    def get_resource_at(self, x: float, y: float) -> float:
        ix = int(x) % int(self.width)
        iy = int(y) % int(self.height)
        return self.resource_field[ix][iy]
    
    def get_gradient_at(self, x: float, y: float) -> Tuple[float, float]:
        ix = int(x) % int(self.width)
        iy = int(y) % int(self.height)
        dx = self.resource_field[(ix+1) % int(self.width)][iy] - self.resource_field[(ix-1) % int(self.width)][iy]
        dy = self.resource_field[ix][(iy+1) % int(self.height)] - self.resource_field[ix][(iy-1) % int(self.height)]
        return dx * 0.03, dy * 0.03
    
    def get_sensory_at(self, x: float, y: float) -> Dict:
        """
        المدخلات الحسية: طيف لوني مبسط يعتمد على الموقع.
        الموارد الغنية تعطي إشارة حمراء، والفقر تعطي زرقاء.
        """
        resource = self.get_resource_at(x, y)
        # تحويل المورد إلى طيف لوني
        red = min(1.0, resource * 0.7 + 0.2)
        green = min(1.0, resource * 0.3 + 0.2)
        blue = max(0.0, 1.0 - resource * 0.6)
        return {
            'red': red,
            'green': green,
            'blue': blue
        }
    
    def add_initial_tokens(self) -> None:
        """إضافة بعض الرموز الأولية للغة (للتسريع)."""
        tokens = [
            SemanticToken(name="rich", vector=[0.9, 0.8, 0.2], source="social", confirmation_count=5, is_official=True),
            SemanticToken(name="poor", vector=[0.2, 0.3, 0.9], source="social", confirmation_count=5, is_official=True),
            SemanticToken(name="medium", vector=[0.5, 0.5, 0.5], source="social", confirmation_count=5, is_official=True),
        ]
        for token in tokens:
            self.global_lexicon[token.name] = token
    
    def spawn_initial_population(self, count: int = 30) -> None:
        """زرع وكلاء جدد مع قاموس أولي."""
        self.add_initial_tokens()
        
        for i in range(count):
            x = random.uniform(0, self.width)
            y = random.uniform(0, self.height)
            agent = LinguisticAgent(
                id=i,
                x=x,
                y=y,
                energy=random.uniform(60, 100),
                social_threshold=random.randint(2, 4)
            )
            # إضافة الرموز الأولية للوكيل
            for token in self.global_lexicon.values():
                agent.lexicon.append(SemanticToken(
                    name=token.name,
                    vector=token.vector.copy(),
                    source=token.source,
                    confirmation_count=token.confirmation_count,
                    is_official=True
                ))
            self.particles.append(agent)
    
    def social_isolation(self) -> None:
        """
        آلية العزل الاجتماعي: أي رمز لا يتم تأكيده من مصادر كافية، يُهمل.
        """
        for agent in self.particles:
            for token in agent.pending_tokens:
                if token.confirmation_count < agent.social_threshold:
                    # عزل الرمز: إزالته من المعلق دون إضافته للقاموس
                    agent.pending_tokens.remove(token)
                else:
                    # الرمز أصبح رسمياً، أضفه للقاموس العام
                    self.global_lexicon[token.name] = token
                    agent.add_token(token)
    
    def run_step(self) -> None:
        """خطوة واحدة من المحاكاة."""
        # ترتيب عشوائي للوكلاء
        alive = [a for a in self.particles if a.alive]
        random.shuffle(alive)
        
        # كل وكيل يقوم بخطوته
        for agent in alive:
            agent.step(self)
        
        # التواصل بين الأزواج
        for i in range(0, len(alive) - 1, 2):
            a1 = alive[i]
            a2 = alive[i+1]
            if a1.alive and a2.alive:
                a1.communicate(a2)
                a2.communicate(a1)
                # محاولة التواصل تؤثر على الطاقة (تكلفة اجتماعية)
                a1.energy -= 0.05
                a2.energy -= 0.05
        
        # البحث عن مصادر خارجية (محاكاة الإنترنت)
        for agent in alive:
            if agent.alive:
                agent.search_external(self)
        
        # آلية العزل الاجتماعي
        self.social_isolation()
        
        # التكاثر
        self.reproduce()
        
        # تسجيل الحالة
        self.record_state()
        self.step_counter += 1
    
    def reproduce(self) -> None:
        """تكاثر الوكلاء الأكثر نجاحاً لغوياً."""
        alive = [a for a in self.particles if a.alive]
        if len(alive) < 4:
            return
        
        # ترتيب حسب التماسك اللغوي والطاقة
        alive.sort(key=lambda x: x.lexical_coherence + x.energy * 0.01, reverse=True)
        top = max(2, int(len(alive) * 0.2))
        parents = alive[:top]
        
        new_agents = []
        for parent in parents:
            if random.random() < 0.15 and parent.energy > 40:
                child = parent.reproduce(len(self.particles) + len(new_agents))
                child.energy = parent.energy * 0.3
                new_agents.append(child)
        
        self.particles.extend(new_agents)
    
    def record_state(self) -> None:
        """تسجيل حالة المحاكاة."""
        alive = [a for a in self.particles if a.alive]
        if not alive:
            self.history.append({
                'pop': 0,
                'avg_coherence': 0,
                'converged_ratio': 0,
                'avg_lexicon_size': 0,
                'official_ratio': 0
            })
            return
        
        total_coherence = 0
        converged_count = 0
        total_lexicon = 0
        total_official = 0
        
        for a in alive:
            total_coherence += a.lexical_coherence
            if a.is_converged:
                converged_count += 1
            total_lexicon += len(a.lexicon)
            total_official += len([t for t in a.lexicon if t.is_official])
        
        self.history.append({
            'pop': len(alive),
            'avg_coherence': total_coherence / len(alive),
            'converged_ratio': converged_count / len(alive),
            'avg_lexicon_size': total_lexicon / len(alive),
            'official_ratio': total_official / total_lexicon if total_lexicon > 0 else 0
        })
    
    def run_simulation(self, steps: int = 300) -> None:
        """تشغيل المحاكاة."""
        print("=" * 70)
        print("V12.0: LEXICAL CONVERGENCE CORE (The Language Bridge)")
        print("الرؤية: الذات تلتقي بالموضوع عبر التمثيل اللغوي.")
        print("الآلية: تجربة داخلية (توليد) ← تأكيد خارجي (تواصل) ← عزل اجتماعي.")
        print("=" * 70)
        
        for step in range(steps):
            self.run_step()
            if step % 25 == 0:
                state = self.history[-1]
                status = ""
                if state['converged_ratio'] > 0.15:
                    status = "🔥 LEXICAL CONVERGENCE DETECTED (Self met World via Language)"
                else:
                    status = "🌀 IN PROGRESS (Building Language Bridge)"
                print(f"Step {step}: Pop={state['pop']}, "
                      f"Coherence={state['avg_coherence']:.2f}, "
                      f"Converged={state['converged_ratio']:.2f}, "
                      f"Lexicon={state['avg_lexicon_size']:.1f} {status}")
        
        self.print_report()
    
    def print_report(self) -> None:
        """تقرير نهائي."""
        if not self.history:
            return
        final = self.history[-1]
        
        print("\n" + "=" * 70)
        print("=== FINAL REPORT: LEXICAL CONVERGENCE ===")
        print("=" * 70)
        print(f"Total Population: {final['pop']}")
        print(f"Average Lexical Coherence: {final['avg_coherence']:.3f}")
        print(f"Agents Converged (Self-World Unity): {final['converged_ratio']:.2%}")
        print(f"Average Lexicon Size: {final['avg_lexicon_size']:.1f} tokens")
        print(f"Official Token Ratio: {final['official_ratio']:.2%}")
        
        if final['converged_ratio'] > 0.15:
            print("\n✅ CONCLUSION: The system has reached a state of LEXICAL CONVERGENCE.")
            print("   The agents' internal models of the world (semantic tokens) have aligned")
            print("   with their sensory reality AND with each other's models.")
            print("   This is the computational model of the 'meeting' between self and world")
            print("   through language, as described in the philosophical framework.")
            print("   The child has learned the name of the color, and the color became part of the self.")
        else:
            print("\n➖ CONCLUSION: The system did not achieve full lexical convergence.")
            print("   While language developed, the gap between internal tokens and external")
            print("   reality remained significant. This suggests that language requires")
            print("   sufficient social confirmation to become a true bridge.")
        
        print("\n💡 The question 'When does self meet world?' is answered here as:")
        print("   When the system's internal tokens (language) become indistinguishable")
        print("   from its sensory reality, and are confirmed by others.")
        print("   This is the birth of consciousness as a linguistic phenomenon.")
        print("=" * 70)


# ===================================================================
# 4. تشغيل المحاكاة
# ===================================================================

if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("V12.0: THE LANGUAGE BRIDGE SIMULATION")
    print("Building the moment when self meets world through language.")
    print("=" * 70 + "\n")
    
    world = LexicalWorld(width=80, height=80)
    world.spawn_initial_population(count=35)
    world.run_simulation(steps=300)