package com.music.recommendation.service.recommendation;

import com.music.recommendation.entity.Song;
import com.music.recommendation.entity.UserSongInteraction;
import com.music.recommendation.repository.UserSongInteractionRepository;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.transaction.interceptor.TransactionAspectSupport;

import java.time.LocalDateTime;
import java.util.*;
import java.util.function.Function;
import java.util.stream.Collectors;

/**
 * 推荐系统离线评估器
 *
 * 当前评估协议（v2）：
 *   1. 活跃用户：按 last_played_at（缺失时回退 liked_at/created_at）升序排序，
 *      每个用户留最后 20% 的交互作为测试集，其余作为训练集（时间切分，避免随机切分泄漏未来行为）。
 *   2. 冷启动模拟：每个交互数 ≥ 10 的用户只保留最早 3 条交互作为训练集，
 *      其余交互中取最早 5 条作为 ground truth，剩余全部移出训练集。
 *   3. 评估过程在单个事务内完成，结束时强制 rollback，不向线上库提交任何删改。
 *   4. 输出纯 ItemCF 对照行，避免再把 UserCF+ItemCF 的混合结果标成 ItemCF。
 *
 * 指标：
 *   - Precision@K、Recall@K、NDCG@K
 */
@Service
public class RecommendationEvaluator {

    private static final Logger log = LoggerFactory.getLogger(RecommendationEvaluator.class);

    /** 测试集比例：按时间排序后留最后 20% 交互作为 ground truth */
    private static final double TEST_RATIO = 0.2;
    /** 评估时每个算法生成的候选数量 */
    private static final int EVAL_TOP_K = 20;

    private static final String SPLIT_TIME_HOLDOUT = "TIME_HOLDOUT_LAST_20PCT";
    private static final String SPLIT_COLD_START = "COLD_START_EARLIEST_3";

    /** 模拟冷启动：每个用户只保留最早 3 条交互做训练 */
    private static final int SIM_COLD_START_TRAIN_MAX = 3;
    /** ground truth 上限：5 首，和活跃用户组约 4-6 首的留出量级一致 */
    private static final int SIM_COLD_START_GT_CAP = 5;
    /** 只取交互数 ≥ 10 的用户（保证有足够数据"删"出来做 ground truth） */
    private static final int SIM_COLD_START_MIN_INTERACTIONS = 10;
    /** 批量删除时每批的 ID 数量，避免 IN 列表过大 */
    private static final int DELETE_BATCH_SIZE = 500;

    private final UserSongInteractionRepository interactionRepository;
    private final CollaborativeRecommender cfRecommender;
    private final AlsRecommender alsRecommender;
    private final ContentBasedRecommender cbRecommender;
    private final HybridRecommenderService hybridRecommender;
    private final VectorRecommender vectorRecommender;

    public RecommendationEvaluator(UserSongInteractionRepository interactionRepository,
                                   CollaborativeRecommender cfRecommender,
                                   AlsRecommender alsRecommender,
                                   ContentBasedRecommender cbRecommender,
                                   HybridRecommenderService hybridRecommender,
                                   VectorRecommender vectorRecommender) {
        this.interactionRepository = interactionRepository;
        this.cfRecommender = cfRecommender;
        this.alsRecommender = alsRecommender;
        this.cbRecommender = cbRecommender;
        this.hybridRecommender = hybridRecommender;
        this.vectorRecommender = vectorRecommender;
    }

    /**
     * 单个算法的评估结果
     */
    public static class EvalResult {
        public String algorithm;
        public int testUsers;
        public double precisionAt5;
        public double precisionAt10;
        public double recallAt5;
        public double recallAt10;
        public double ndcgAt5;
        public double ndcgAt10;
        public long durationMs;

        public Map<String, Object> toMap() {
            Map<String, Object> m = new LinkedHashMap<>();
            m.put("algorithm", algorithm);
            m.put("testUsers", testUsers);
            m.put("precision@5", round3(precisionAt5));
            m.put("precision@10", round3(precisionAt10));
            m.put("recall@5", round3(recallAt5));
            m.put("recall@10", round3(recallAt10));
            m.put("ndcg@5", round3(ndcgAt5));
            m.put("ndcg@10", round3(ndcgAt10));
            m.put("durationMs", durationMs);
            return m;
        }

        private static double round3(double v) {
            return Math.round(v * 1000.0) / 1000.0;
        }
    }

    /**
     * 一次评估的完整报告：算法指标 + 评估口径元数据
     */
    public static class EvaluationReport {
        public String splitMode;
        public boolean vectorAvailable;
        public boolean pureItemCf;
        public int testUsers;
        public long durationMs;
        public List<EvalResult> algorithms = new ArrayList<>();
    }

    /**
     * 活跃用户时间切分评估。
     *
     * 事务说明：评估期间删除的测试交互不会提交，方法结束时强制 rollback；
     * 其他会话在默认隔离级别下看不到未提交删除，线上数据保持不变。
     */
    @Transactional(rollbackFor = Exception.class)
    public EvaluationReport evaluateAll() {
        long start = System.currentTimeMillis();
        EvaluationReport report = buildReport(SPLIT_TIME_HOLDOUT);

        try {
            List<UserSongInteraction> allInteractions = interactionRepository.findAll();
            if (allInteractions.isEmpty()) {
                log.warn("[Evaluator] 无交互数据，无法评估");
                report.durationMs = System.currentTimeMillis() - start;
                return report;
            }

            Map<Long, List<UserSongInteraction>> userInteractions = groupByUser(allInteractions);
            Map<Long, Set<Long>> testSets = new LinkedHashMap<>();
            List<Long> toRemoveIds = new ArrayList<>();

            for (Map.Entry<Long, List<UserSongInteraction>> entry : userInteractions.entrySet()) {
                List<UserSongInteraction> interactions = entry.getValue();
                if (interactions.size() < 3) continue;

                HoldoutSplit split = splitTimeHoldout(interactions);
                if (split.testSongIds.isEmpty()) continue;

                testSets.put(entry.getKey(), split.testSongIds);
                toRemoveIds.addAll(split.toRemoveIds);
            }

            if (testSets.isEmpty()) {
                log.warn("[Evaluator] 没有足够的活跃用户用于评估");
                report.durationMs = System.currentTimeMillis() - start;
                return report;
            }

            log.info("[Evaluator] 时间切分完成：{} 个用户，平均每用户隐去 {} 首歌",
                    testSets.size(),
                    testSets.values().stream().mapToInt(Set::size).average().orElse(0));

            deleteInBatches(toRemoveIds);
            interactionRepository.flush();
            // 评估必须基于临时删改后的训练集训练，不能复用线上模型
            invalidateAlsQuietly();

            List<EvalResult> results = new ArrayList<>();
            results.add(evaluateAlgorithm("协同过滤 (UserCF+ItemCF)", testSets,
                    uid -> cfRecommender.recommend(uid, EVAL_TOP_K)));
            results.add(evaluateAlgorithm("纯 ItemCF (物品共现)", testSets,
                    uid -> cfRecommender.recommendItemCfOnly(uid, EVAL_TOP_K)));
            results.add(evaluateAlgorithm("ALS 矩阵分解", testSets,
                    uid -> alsRecommender.recommend(uid, EVAL_TOP_K)));
            results.add(evaluateAlgorithm("内容推荐", testSets,
                    uid -> cbRecommender.recommend(uid, EVAL_TOP_K)));
            results.add(evaluateAlgorithm("混合推荐", testSets,
                    uid -> hybridRecommender.recommend(uid, EVAL_TOP_K)));

            report.algorithms = results;
            report.testUsers = testSets.size();
            report.durationMs = System.currentTimeMillis() - start;

            log.info("[Evaluator] 评估完成，总耗时 {} ms", report.durationMs);
            return report;
        } finally {
            invalidateAlsQuietly();
            markRollbackOnly();
        }
    }

    /**
     * 冷启动模拟评估：每个活跃用户只保留最早 3 条交互做训练，
     * 其余交互中取最早 5 条作为 ground truth，并全部移出训练集。
     */
    @Transactional(rollbackFor = Exception.class)
    public EvaluationReport evaluateColdStart() {
        long start = System.currentTimeMillis();
        EvaluationReport report = buildReport(SPLIT_COLD_START);

        try {
            List<UserSongInteraction> allInteractions = interactionRepository.findAll();
            if (allInteractions.isEmpty()) {
                log.warn("[Evaluator-Cold] 无交互数据");
                report.durationMs = System.currentTimeMillis() - start;
                return report;
            }

            Map<Long, List<UserSongInteraction>> userInteractions = groupByUser(allInteractions);
            Map<Long, Set<Long>> groundTruthSets = new LinkedHashMap<>();
            List<Long> toRemoveIds = new ArrayList<>();

            for (Map.Entry<Long, List<UserSongInteraction>> entry : userInteractions.entrySet()) {
                List<UserSongInteraction> interactions = entry.getValue();
                if (interactions.size() < SIM_COLD_START_MIN_INTERACTIONS) continue;

                ColdStartSplit split = splitColdStart(interactions);
                if (split.groundTruthSongIds.isEmpty()) continue;

                groundTruthSets.put(entry.getKey(), split.groundTruthSongIds);
                toRemoveIds.addAll(split.toRemoveIds);
            }

            if (groundTruthSets.isEmpty()) {
                log.warn("[Evaluator-Cold] 没有足够的活跃用户模拟冷启动");
                report.durationMs = System.currentTimeMillis() - start;
                return report;
            }

            log.info("[Evaluator-Cold] 冷启动模拟：{} 个用户，每人保留最早 3 条训练，平均 ground truth {} 首",
                    groundTruthSets.size(),
                    groundTruthSets.values().stream().mapToInt(Set::size).average().orElse(0));

            deleteInBatches(toRemoveIds);
            interactionRepository.flush();
            invalidateAlsQuietly();

            List<EvalResult> results = new ArrayList<>();
            results.add(evaluateAlgorithm("协同过滤 (UserCF+ItemCF)", groundTruthSets,
                    uid -> cfRecommender.recommend(uid, EVAL_TOP_K)));
            results.add(evaluateAlgorithm("纯 ItemCF (物品共现)", groundTruthSets,
                    uid -> cfRecommender.recommendItemCfOnly(uid, EVAL_TOP_K)));
            results.add(evaluateAlgorithm("ALS 矩阵分解", groundTruthSets,
                    uid -> alsRecommender.recommend(uid, EVAL_TOP_K)));
            results.add(evaluateAlgorithm("内容推荐", groundTruthSets,
                    uid -> cbRecommender.recommend(uid, EVAL_TOP_K)));
            results.add(evaluateAlgorithm("混合推荐", groundTruthSets,
                    uid -> hybridRecommender.recommend(uid, EVAL_TOP_K)));

            report.algorithms = results;
            report.testUsers = groundTruthSets.size();
            report.durationMs = System.currentTimeMillis() - start;

            log.info("[Evaluator-Cold] 冷启动评估完成，总耗时 {} ms", report.durationMs);
            return report;
        } finally {
            invalidateAlsQuietly();
            markRollbackOnly();
        }
    }

    private EvaluationReport buildReport(String splitMode) {
        EvaluationReport report = new EvaluationReport();
        report.splitMode = splitMode;
        report.vectorAvailable = vectorRecommender != null && vectorRecommender.isAvailable();
        report.pureItemCf = true;
        return report;
    }

    /**
     * 评估单个算法。训练集已在进入本方法前准备好，这里只做推荐与指标计算。
     */
    private EvalResult evaluateAlgorithm(String algoName,
                                         Map<Long, Set<Long>> testSets,
                                         Function<Long, List<Song>> recommender) {
        long start = System.currentTimeMillis();

        double sumPrecision5 = 0, sumPrecision10 = 0;
        double sumRecall5 = 0, sumRecall10 = 0;
        double sumNdcg5 = 0, sumNdcg10 = 0;
        int validUsers = 0;

        log.info("[Evaluator] 开始评估算法: {}", algoName);

        for (Map.Entry<Long, Set<Long>> entry : testSets.entrySet()) {
            Long userId = entry.getKey();
            Set<Long> groundTruth = entry.getValue();
            if (groundTruth.isEmpty()) continue;

            List<Song> recommended;
            try {
                recommended = recommender.apply(userId);
                if (recommended == null) recommended = Collections.emptyList();
            } catch (Exception e) {
                log.warn("[Evaluator] 算法 {} 对用户 {} 推荐异常: {}", algoName, userId, e.getMessage());
                recommended = Collections.emptyList();
            }

            List<Long> recommendedIds = recommended.stream()
                    .map(Song::getId)
                    .filter(Objects::nonNull)
                    .collect(Collectors.toList());

            sumPrecision5 += precisionAt(recommendedIds, groundTruth, 5);
            sumPrecision10 += precisionAt(recommendedIds, groundTruth, 10);
            sumRecall5 += recallAt(recommendedIds, groundTruth, 5);
            sumRecall10 += recallAt(recommendedIds, groundTruth, 10);
            sumNdcg5 += ndcgAt(recommendedIds, groundTruth, 5);
            sumNdcg10 += ndcgAt(recommendedIds, groundTruth, 10);
            validUsers++;
        }

        EvalResult result = new EvalResult();
        result.algorithm = algoName;
        result.testUsers = validUsers;

        if (validUsers > 0) {
            result.precisionAt5 = sumPrecision5 / validUsers;
            result.precisionAt10 = sumPrecision10 / validUsers;
            result.recallAt5 = sumRecall5 / validUsers;
            result.recallAt10 = sumRecall10 / validUsers;
            result.ndcgAt5 = sumNdcg5 / validUsers;
            result.ndcgAt10 = sumNdcg10 / validUsers;
        }
        result.durationMs = System.currentTimeMillis() - start;

        log.info("[Evaluator] 算法 {} 评估完成: {}", algoName, result.toMap());
        return result;
    }

    // ==================== 数据隔离辅助方法 ====================

    private Map<Long, List<UserSongInteraction>> groupByUser(List<UserSongInteraction> interactions) {
        return interactions.stream().collect(Collectors.groupingBy(
                UserSongInteraction::getUserId, LinkedHashMap::new, Collectors.toList()));
    }

    /**
     * 临时删除指定 ID 的交互。调用方必须在事务中执行，并在结束时 rollback。
     */
    private void deleteInBatches(Collection<Long> ids) {
        if (ids == null || ids.isEmpty()) return;

        List<Long> uniqueIds = ids.stream()
                .filter(Objects::nonNull)
                .distinct()
                .collect(Collectors.toList());

        for (int i = 0; i < uniqueIds.size(); i += DELETE_BATCH_SIZE) {
            int end = Math.min(i + DELETE_BATCH_SIZE, uniqueIds.size());
            interactionRepository.deleteByIdIn(uniqueIds.subList(i, end));
        }
        log.info("[Evaluator] 临时移除 {} 条交互（事务结束回滚）", uniqueIds.size());
    }

    private void invalidateAlsQuietly() {
        if (alsRecommender == null) return;
        try {
            alsRecommender.invalidateModel();
        } catch (Exception e) {
            log.debug("[Evaluator] ALS 模型失效失败: {}", e.getMessage());
        }
    }

    /**
     * 标记当前事务回滚。评估只读，任何临时删除都必须在结束时撤销。
     */
    private void markRollbackOnly() {
        try {
            TransactionAspectSupport.currentTransactionStatus().setRollbackOnly();
        } catch (RuntimeException e) {
            // 单元测试直接调用时没有事务上下文，或事务已结束；都无需再标记
            log.debug("[Evaluator] 跳过 rollback-only 标记: {}", e.getMessage());
        }
    }

    // ==================== 时间切分辅助方法 ====================

    /**
     * 交互的有效时间：优先 last_played_at，缺失时回退 liked_at，再回退 created_at。
     */
    static LocalDateTime effectiveTime(UserSongInteraction interaction) {
        if (interaction == null) return LocalDateTime.MIN;
        if (interaction.getLastPlayedAt() != null) return interaction.getLastPlayedAt();
        if (interaction.getLikedAt() != null) return interaction.getLikedAt();
        if (interaction.getCreatedAt() != null) return interaction.getCreatedAt();
        return LocalDateTime.MIN;
    }

    /**
     * 留出条数：四舍五入 20%，至少 1 条，且必须给训练集至少留 1 条。
     */
    static int holdoutSize(int total) {
        if (total <= 1) return 0;
        return Math.max(1, Math.min(total - 1, (int) Math.round(total * TEST_RATIO)));
    }

    static List<UserSongInteraction> sortByEffectiveTime(Collection<UserSongInteraction> interactions) {
        List<UserSongInteraction> sorted = new ArrayList<>(interactions);
        sorted.sort(Comparator
                .comparing(RecommendationEvaluator::effectiveTime)
                .thenComparing(it -> it.getId() == null ? Long.MAX_VALUE : it.getId()));
        return sorted;
    }

    /**
     * 时间切分：最后一个 holdoutSize 条交互作为测试集。
     */
    static HoldoutSplit splitTimeHoldout(List<UserSongInteraction> interactions) {
        List<UserSongInteraction> sorted = sortByEffectiveTime(interactions);
        int holdout = holdoutSize(sorted.size());
        if (holdout <= 0) {
            return new HoldoutSplit(sorted, List.of(), Set.of(), List.of());
        }

        int trainEnd = sorted.size() - holdout;
        List<UserSongInteraction> train = new ArrayList<>(sorted.subList(0, trainEnd));
        List<UserSongInteraction> test = new ArrayList<>(sorted.subList(trainEnd, sorted.size()));

        Set<Long> testSongIds = test.stream()
                .map(UserSongInteraction::getSongId)
                .filter(Objects::nonNull)
                .collect(Collectors.toCollection(LinkedHashSet::new));
        List<Long> toRemoveIds = test.stream()
                .map(UserSongInteraction::getId)
                .filter(Objects::nonNull)
                .collect(Collectors.toList());

        return new HoldoutSplit(train, test, testSongIds, toRemoveIds);
    }

    /**
     * 冷启动切分：最早 3 条作为训练集；其余交互中取最早 5 条作为 ground truth，
     * 但所有非训练交互都要从训练库中移除，避免推荐器看到 ground truth。
     */
    static ColdStartSplit splitColdStart(List<UserSongInteraction> interactions) {
        List<UserSongInteraction> sorted = sortByEffectiveTime(interactions);
        int trainCount = Math.min(SIM_COLD_START_TRAIN_MAX, Math.max(0, sorted.size() - 1));

        List<UserSongInteraction> train = new ArrayList<>(sorted.subList(0, trainCount));
        List<UserSongInteraction> remaining = new ArrayList<>(sorted.subList(trainCount, sorted.size()));
        List<UserSongInteraction> groundTruth = remaining.size() > SIM_COLD_START_GT_CAP
                ? new ArrayList<>(remaining.subList(0, SIM_COLD_START_GT_CAP))
                : new ArrayList<>(remaining);

        Set<Long> groundTruthSongIds = groundTruth.stream()
                .map(UserSongInteraction::getSongId)
                .filter(Objects::nonNull)
                .collect(Collectors.toCollection(LinkedHashSet::new));
        List<Long> toRemoveIds = remaining.stream()
                .map(UserSongInteraction::getId)
                .filter(Objects::nonNull)
                .collect(Collectors.toList());

        return new ColdStartSplit(train, groundTruth, groundTruthSongIds, toRemoveIds);
    }

    /** 活跃用户时间切分结果 */
    static final class HoldoutSplit {
        final List<UserSongInteraction> train;
        final List<UserSongInteraction> test;
        final Set<Long> testSongIds;
        final List<Long> toRemoveIds;

        HoldoutSplit(List<UserSongInteraction> train, List<UserSongInteraction> test,
                     Set<Long> testSongIds, List<Long> toRemoveIds) {
            this.train = train;
            this.test = test;
            this.testSongIds = testSongIds;
            this.toRemoveIds = toRemoveIds;
        }
    }

    /** 冷启动模拟切分结果 */
    static final class ColdStartSplit {
        final List<UserSongInteraction> train;
        final List<UserSongInteraction> groundTruth;
        final Set<Long> groundTruthSongIds;
        final List<Long> toRemoveIds;

        ColdStartSplit(List<UserSongInteraction> train, List<UserSongInteraction> groundTruth,
                       Set<Long> groundTruthSongIds, List<Long> toRemoveIds) {
            this.train = train;
            this.groundTruth = groundTruth;
            this.groundTruthSongIds = groundTruthSongIds;
            this.toRemoveIds = toRemoveIds;
        }
    }

    // ==================== 指标计算 ====================

    /**
     * Precision@K：推荐前 K 首中，有多少是用户真正听过的
     * P@K = |推荐结果前K ∩ ground truth| / K
     */
    private double precisionAt(List<Long> recommended, Set<Long> groundTruth, int k) {
        int limit = Math.min(k, recommended.size());
        if (limit == 0) return 0.0;

        int hits = 0;
        for (int i = 0; i < limit; i++) {
            if (groundTruth.contains(recommended.get(i))) hits++;
        }
        return (double) hits / k;
    }

    /**
     * Recall@K：用户实际听过的歌中，有多少被推荐到了前 K
     * R@K = |推荐结果前K ∩ ground truth| / |ground truth|
     */
    private double recallAt(List<Long> recommended, Set<Long> groundTruth, int k) {
        if (groundTruth.isEmpty()) return 0.0;
        int limit = Math.min(k, recommended.size());

        int hits = 0;
        for (int i = 0; i < limit; i++) {
            if (groundTruth.contains(recommended.get(i))) hits++;
        }
        return (double) hits / groundTruth.size();
    }

    /**
     * NDCG@K：Normalized Discounted Cumulative Gain
     * 考虑排序位置的指标，排名越靠前的相关歌曲贡献越大
     *
     * DCG@K = Σ (rel_i / log2(i+1))  ，i 从 1 开始
     * IDCG@K = 理想排序下的 DCG（所有 ground truth 都排在最前面）
     * NDCG@K = DCG@K / IDCG@K
     */
    private double ndcgAt(List<Long> recommended, Set<Long> groundTruth, int k) {
        int limit = Math.min(k, recommended.size());
        if (limit == 0 || groundTruth.isEmpty()) return 0.0;

        // 计算 DCG
        double dcg = 0;
        for (int i = 0; i < limit; i++) {
            int rel = groundTruth.contains(recommended.get(i)) ? 1 : 0;
            // 位置从 1 开始，log2(i+2) 因为 i 是 0-based
            // Java 17 没有 Math.log2，手动算
            dcg += rel / (Math.log(i + 2) / Math.log(2));
        }

        // 计算 IDCG（理想排序：所有 ground truth 排在最前面）
        double idcg = 0;
        int idealLimit = Math.min(k, groundTruth.size());
        for (int i = 0; i < idealLimit; i++) {
            idcg += 1.0 / (Math.log(i + 2) / Math.log(2));
        }

        if (idcg == 0) return 0.0;
        return dcg / idcg;
    }
}
